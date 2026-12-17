//! CSR liveness checking for TLA+ temporal properties.
//!
//! A hash-consed flat `TempExprPool` holds temporal formulas (structurally equal formulas share one
//! `TempId`). `normalize_temporal` pushes negation inward, simplifies, expands into DNF and splits
//! every disjunct into a Possible Error Model (PEM: `ae_state`, `ae_action` and `ea` constraints)
//! plus a residual formula that is compiled into a particle tableau. `check_liveness` searches the
//! product of a `types.CsrGraph` (plus implicit stuttering steps) and each tableau with an
//! iterative Tarjan SCC, and reconstructs a shortest stem plus cycle lasso for a fair violating
//! component.
//!
//! There is no recursion anywhere: every tree or graph walk uses an explicit, bounded stack.
//! Formula atoms are evaluated through the `GraphEvaluator` interface, so this module works
//! identically over general and bitpacked state graphs without importing either backend.

const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");

pub const TempId = u32;
pub const invalid_id: u32 = types.invalid_id;

pub const level_constant: u8 = 0;
pub const level_state: u8 = 1;
pub const level_action: u8 = 2;
pub const level_temporal: u8 = 3;

const steps_max: u32 = 1 << 26;
const dnf_clauses_max: u32 = 100_000;
const particles_max: u32 = 20_000;
const arena_max: u32 = 1 << 28;
const product_max: u64 = 1 << 31;
const buckets_initial: u32 = 256;
const unvisited: i64 = -2;
const path_root: i64 = -1;

comptime {
    assert(level_constant < level_state);
    assert(level_state < level_action);
    assert(level_action < level_temporal);
    assert(std.math.isPowerOfTwo(buckets_initial));
    assert(dnf_clauses_max < steps_max);
    assert(product_max < invalid_id);
}

/// Errors a `GraphEvaluator` callback may report.
pub const EvalError = error{ EvalFailed, OutOfMemory };

pub const Error = error{
    OutOfMemory,
    EvalFailed,
    /// TLC cannot handle the temporal formula: an action appears outside a []<> or <>[] context.
    ActionOutsideFairness,
    /// An action-level atom was evaluated where only a state is available.
    ActionInStatePosition,
    /// DNF blow-up of the temporal formula.
    FormulaTooLarge,
    /// Particle tableau blow-up.
    TableauTooLarge,
    /// The (state, particle) product graph exceeds the index space.
    ProductTooLarge,
    StepLimitExceeded,
    /// Internal invariant: a path inside a fair SCC must always exist.
    InternalNoPath,
};

pub const Range = struct {
    start: u32 = 0,
    len: u32 = 0,
};

pub const TempKind = enum(u8) {
    bool_const,
    atom,
    not_op,
    and_op,
    or_op,
    always,
    eventually,
};

pub const TempNode = struct {
    kind: TempKind,
    level: u8,
    /// The boolean value (0/1), the atom index, or the only child of not/always/eventually.
    a: u32,
    kids_start: u32,
    kids_len: u32,
};

/// What a formula atom denotes; decides which `GraphEvaluator` callback evaluates it.
pub const AtomKind = enum(u8) {
    /// A state predicate (constant-level predicates are atoms of this kind too).
    state_pred,
    /// An action predicate such as `<<A>>_v`, `[A]_v` parts or `v' = v`.
    action_pred,
    /// `ENABLED <<A>>_v`, a state-level atom evaluated by `enabled_angle`.
    enabled_angle,
};

pub const AtomInfo = struct {
    kind: AtomKind,
    ext_id: u32,
};

/// Flat hash-consed arena of temporal formulas. No reference counting: nodes live until `deinit`.
pub const TempExprPool = struct {
    nodes: std.ArrayList(TempNode),
    kids: std.ArrayList(TempId),
    atoms: std.ArrayList(AtomInfo),
    buckets: std.ArrayList(u32),
    scratch: std.ArrayList(TempId),
    mask: u32,

    pub fn init(gpa: std.mem.Allocator) Error!TempExprPool {
        var buckets: std.ArrayList(u32) = .empty;
        try buckets.resize(gpa, buckets_initial);
        @memset(buckets.items, invalid_id);
        assert(buckets.items.len == buckets_initial);
        assert(std.math.isPowerOfTwo(buckets.items.len));
        return .{
            .nodes = .empty,
            .kids = .empty,
            .atoms = .empty,
            .buckets = buckets,
            .scratch = .empty,
            .mask = buckets_initial - 1,
        };
    }

    pub fn deinit(self: *TempExprPool, gpa: std.mem.Allocator) void {
        assert(self.buckets.items.len == @as(usize, self.mask) + 1);
        assert(self.nodes.items.len < invalid_id);
        self.nodes.deinit(gpa);
        self.kids.deinit(gpa);
        self.atoms.deinit(gpa);
        self.buckets.deinit(gpa);
        self.scratch.deinit(gpa);
        self.* = undefined;
    }

    pub fn count(self: *const TempExprPool) u32 {
        assert(self.nodes.items.len < invalid_id);
        assert(self.buckets.items.len > self.nodes.items.len);
        return @intCast(self.nodes.items.len);
    }

    pub fn node(self: *const TempExprPool, id: TempId) TempNode {
        assert(id < self.nodes.items.len);
        const n = self.nodes.items[id];
        assert(n.level <= level_temporal);
        return n;
    }

    pub fn level(self: *const TempExprPool, id: TempId) u8 {
        const lvl = self.node(id).level;
        assert(lvl <= level_temporal);
        return lvl;
    }

    pub fn kids_of(self: *const TempExprPool, id: TempId) []const TempId {
        const n = self.node(id);
        const end: u32 = n.kids_start + n.kids_len;
        assert(end <= self.kids.items.len);
        if (n.kids_len > 0) assert(n.kind == .and_op or n.kind == .or_op);
        return self.kids.items[n.kids_start..end];
    }

    pub fn bool_const(self: *TempExprPool, gpa: std.mem.Allocator, value: bool) Error!TempId {
        const id = try self.leaf(gpa, .bool_const, level_constant, @intFromBool(value));
        assert(self.node(id).kind == .bool_const);
        assert((self.node(id).a == 1) == value);
        return id;
    }

    /// Registers (or finds) the atom `(kind, ext_id)` and returns its formula node.
    pub fn add_atom(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        kind: AtomKind,
        ext_id: u32,
    ) Error!TempId {
        var index: u32 = 0;
        while (index < self.atoms.items.len) : (index += 1) {
            const info = self.atoms.items[index];
            if (info.kind == kind and info.ext_id == ext_id) break;
        }
        if (index == self.atoms.items.len) {
            try self.atoms.append(gpa, .{ .kind = kind, .ext_id = ext_id });
        }
        assert(index < self.atoms.items.len);
        const lvl: u8 = if (kind == .action_pred) level_action else level_state;
        return self.atom(gpa, index, lvl);
    }

    /// The formula node of registered atom `atom_index` at `lvl` (at least state level).
    pub fn atom(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        atom_index: u32,
        lvl: u8,
    ) Error!TempId {
        assert(atom_index < self.atoms.items.len);
        assert(lvl <= level_action);
        return self.leaf(gpa, .atom, @max(lvl, level_state), atom_index);
    }

    pub fn negate(self: *TempExprPool, gpa: std.mem.Allocator, x: TempId) Error!TempId {
        const n = self.node(x);
        assert(n.kind != .not_op or n.a < self.nodes.items.len);
        if (n.kind == .bool_const) return self.bool_const(gpa, n.a == 0);
        if (n.kind == .not_op) return n.a;
        return self.unary(gpa, .not_op, n.level, x);
    }

    pub fn always(self: *TempExprPool, gpa: std.mem.Allocator, x: TempId) Error!TempId {
        const n = self.node(x);
        assert(n.level <= level_temporal);
        const id = try self.unary(gpa, .always, level_temporal, x);
        assert(self.node(id).kind == .always);
        return id;
    }

    pub fn eventually(self: *TempExprPool, gpa: std.mem.Allocator, x: TempId) Error!TempId {
        const n = self.node(x);
        assert(n.level <= level_temporal);
        const id = try self.unary(gpa, .eventually, level_temporal, x);
        assert(self.node(id).kind == .eventually);
        return id;
    }

    /// Conjunction (`is_and`) or disjunction with constant folding and flattening.
    /// `items` must not alias the pool's scratch buffer.
    pub fn junction(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        is_and: bool,
        items: []const TempId,
    ) Error!TempId {
        assert(!aliases(self.scratch.items, items));
        self.scratch.clearRetainingCapacity();
        const flat_kind: TempKind = if (is_and) .and_op else .or_op;
        for (items) |x| {
            const n = self.node(x);
            if (n.kind == .bool_const) {
                if ((n.a == 1) != is_and) return x;
            } else if (n.kind == flat_kind) {
                try self.scratch.appendSlice(gpa, self.kids_of(x));
            } else {
                try self.scratch.append(gpa, x);
            }
        }
        if (self.scratch.items.len == 0) return self.bool_const(gpa, is_and);
        if (self.scratch.items.len == 1) return self.scratch.items[0];
        var lvl: u8 = level_constant;
        for (self.scratch.items) |x| lvl = @max(lvl, self.level(x));
        const start: u32 = @intCast(self.kids.items.len);
        try self.kids.appendSlice(gpa, self.scratch.items);
        assert(self.kids.items.len - start == self.scratch.items.len);
        return self.intern(gpa, .{
            .kind = flat_kind,
            .level = lvl,
            .a = 0,
            .kids_start = start,
            .kids_len = @intCast(self.scratch.items.len),
        });
    }

    pub fn conj2(self: *TempExprPool, gpa: std.mem.Allocator, x: TempId, y: TempId) Error!TempId {
        assert(x < self.nodes.items.len);
        assert(y < self.nodes.items.len);
        const pair = [2]TempId{ x, y };
        return self.junction(gpa, true, &pair);
    }

    pub fn disj2(self: *TempExprPool, gpa: std.mem.Allocator, x: TempId, y: TempId) Error!TempId {
        assert(x < self.nodes.items.len);
        assert(y < self.nodes.items.len);
        const pair = [2]TempId{ x, y };
        return self.junction(gpa, false, &pair);
    }

    pub fn implies(self: *TempExprPool, gpa: std.mem.Allocator, x: TempId, y: TempId) Error!TempId {
        assert(x < self.nodes.items.len);
        assert(y < self.nodes.items.len);
        return self.disj2(gpa, try self.negate(gpa, x), y);
    }

    pub fn equiv(self: *TempExprPool, gpa: std.mem.Allocator, x: TempId, y: TempId) Error!TempId {
        assert(x < self.nodes.items.len);
        assert(y < self.nodes.items.len);
        const both = try self.conj2(gpa, x, y);
        const neither = try self.conj2(gpa, try self.negate(gpa, x), try self.negate(gpa, y));
        return self.disj2(gpa, both, neither);
    }

    /// `P ~> Q` == `[](~P \/ <>Q)`.
    pub fn leads_to(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        p: TempId,
        q: TempId,
    ) Error!TempId {
        assert(p < self.nodes.items.len);
        assert(q < self.nodes.items.len);
        const later = try self.eventually(gpa, q);
        return self.always(gpa, try self.disj2(gpa, try self.negate(gpa, p), later));
    }

    /// `WF_v(A)` == `[]<>(~ENABLED <<A>>_v \/ <<A>>_v)`.
    pub fn weak_fair(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        enabled: TempId,
        angle: TempId,
    ) Error!TempId {
        assert(self.level(enabled) <= level_state);
        assert(self.level(angle) <= level_action);
        const body = try self.disj2(gpa, try self.negate(gpa, enabled), angle);
        return self.always(gpa, try self.eventually(gpa, body));
    }

    /// `SF_v(A)` == `<>[]~ENABLED <<A>>_v \/ []<><<A>>_v`.
    pub fn strong_fair(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        enabled: TempId,
        angle: TempId,
    ) Error!TempId {
        assert(self.level(enabled) <= level_state);
        assert(self.level(angle) <= level_action);
        const off = try self.eventually(gpa, try self.always(gpa, try self.negate(gpa, enabled)));
        const taken = try self.always(gpa, try self.eventually(gpa, angle));
        return self.disj2(gpa, off, taken);
    }

    /// `[A]_v` == `A \/ v' = v`; `unchanged` is the action atom for `v' = v`.
    pub fn box_action(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        act: TempId,
        unchanged: TempId,
    ) Error!TempId {
        assert(self.level(act) <= level_action);
        assert(self.level(unchanged) <= level_action);
        return self.disj2(gpa, act, unchanged);
    }

    /// `<<A>>_v` == `A /\ v' # v`; `unchanged` is the action atom for `v' = v`.
    pub fn angle_action(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        act: TempId,
        unchanged: TempId,
    ) Error!TempId {
        assert(self.level(act) <= level_action);
        assert(self.level(unchanged) <= level_action);
        return self.conj2(gpa, act, try self.negate(gpa, unchanged));
    }

    fn leaf(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        kind: TempKind,
        lvl: u8,
        a: u32,
    ) Error!TempId {
        assert(kind == .bool_const or kind == .atom);
        assert(lvl <= level_action);
        return self.intern(gpa, .{
            .kind = kind,
            .level = lvl,
            .a = a,
            .kids_start = @intCast(self.kids.items.len),
            .kids_len = 0,
        });
    }

    fn unary(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        kind: TempKind,
        lvl: u8,
        kid: TempId,
    ) Error!TempId {
        assert(kind == .not_op or kind == .always or kind == .eventually);
        assert(kid < self.nodes.items.len);
        return self.intern(gpa, .{
            .kind = kind,
            .level = lvl,
            .a = kid,
            .kids_start = @intCast(self.kids.items.len),
            .kids_len = 0,
        });
    }

    /// Returns the existing node equal to `proto`, or appends it. `proto`'s kids are the tail of
    /// `kids` and are dropped again when an equal node already exists.
    fn intern(self: *TempExprPool, gpa: std.mem.Allocator, proto: TempNode) Error!TempId {
        assert(proto.kids_start + proto.kids_len == self.kids.items.len);
        assert(proto.level <= level_temporal);
        const h = self.hash_node(proto);
        var slot: u32 = h & self.mask;
        var probes: u32 = 0;
        while (probes <= self.mask) : (probes += 1) {
            const candidate = self.buckets.items[slot];
            if (candidate == invalid_id) break;
            if (self.same_node(candidate, proto)) {
                self.kids.shrinkRetainingCapacity(proto.kids_start);
                return candidate;
            }
            slot = (slot + 1) & self.mask;
        }
        assert(probes <= self.mask);
        if ((self.nodes.items.len + 1) * 4 >= self.buckets.items.len * 3) {
            try self.grow(gpa);
        }
        const id: TempId = @intCast(self.nodes.items.len);
        assert(id < invalid_id);
        try self.nodes.append(gpa, proto);
        self.insert_bucket(id, h);
        return id;
    }

    fn hash_node(self: *const TempExprPool, proto: TempNode) u32 {
        const end = proto.kids_start + proto.kids_len;
        assert(end <= self.kids.items.len);
        assert(proto.level <= level_temporal);
        const prime: u64 = 0x9E37_79B9_7F4A_7C15;
        const head = [_]u64{ @backingInt(proto.kind), proto.level, proto.a, proto.kids_len };
        var h: u64 = 0xCBF2_9CE4_8422_2325;
        for (head) |x| {
            h = (h ^ x) *% prime;
            h ^= h >> 29;
        }
        for (self.kids.items[proto.kids_start..end]) |x| {
            h = (h ^ x) *% prime;
            h ^= h >> 29;
        }
        return @truncate(h ^ (h >> 32));
    }

    fn same_node(self: *const TempExprPool, candidate: TempId, proto: TempNode) bool {
        assert(candidate < self.nodes.items.len);
        const c = self.nodes.items[candidate];
        assert(c.kids_start + c.kids_len <= self.kids.items.len);
        if (c.kind != proto.kind) return false;
        if (c.level != proto.level) return false;
        if (c.a != proto.a) return false;
        if (c.kids_len != proto.kids_len) return false;
        const lhs = self.kids.items[c.kids_start..][0..c.kids_len];
        const rhs = self.kids.items[proto.kids_start..][0..proto.kids_len];
        return std.mem.eql(TempId, lhs, rhs);
    }

    fn insert_bucket(self: *TempExprPool, id: TempId, h: u32) void {
        assert(id < self.nodes.items.len);
        assert(std.math.isPowerOfTwo(self.buckets.items.len));
        var slot: u32 = h & self.mask;
        var probes: u32 = 0;
        while (probes <= self.mask) : (probes += 1) {
            if (self.buckets.items[slot] == invalid_id) {
                self.buckets.items[slot] = id;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
        unreachable;
    }

    fn grow(self: *TempExprPool, gpa: std.mem.Allocator) Error!void {
        const new_cap: usize = self.buckets.items.len * 2;
        assert(std.math.isPowerOfTwo(new_cap));
        assert(new_cap <= 1 << 30);
        try self.buckets.resize(gpa, new_cap);
        @memset(self.buckets.items, invalid_id);
        self.mask = @intCast(new_cap - 1);
        var id: u32 = 0;
        while (id < self.nodes.items.len) : (id += 1) {
            self.insert_bucket(id, self.hash_node(self.nodes.items[id]));
        }
    }
};

fn aliases(buffer: []const TempId, items: []const TempId) bool {
    assert(buffer.len < invalid_id);
    assert(items.len < invalid_id);
    if (buffer.len == 0 or items.len == 0) return false;
    const b_lo = @intFromPtr(buffer.ptr);
    const b_hi = b_lo + buffer.len * @sizeOf(TempId);
    const i_lo = @intFromPtr(items.ptr);
    return i_lo >= b_lo and i_lo < b_hi;
}

// ---- normalisation: negation normal form and temporal simplification ----

const RewriteOp = enum(u8) {
    /// Negation normal form of the node.
    pos,
    /// Negation normal form of the negated node.
    neg,
    /// Temporal simplification of a node in negation normal form.
    simp,
    /// `simp([]x)` for an already simplified `x`.
    alw,
    /// `simp(<>x)` for an already simplified `x`.
    evt,
};

const Task = struct {
    op: RewriteOp,
    node: TempId,
};

const Step = union(enum) {
    done: TempId,
    need: Task,
};

/// Memoised, dependency-driven rewriting with an explicit task stack instead of recursion.
/// A task either completes from memoised sub-results or names one missing sub-task, which is
/// pushed and solved first; the task is then retried.
const Rewriter = struct {
    gpa: std.mem.Allocator,
    pool: *TempExprPool,
    memo: std.AutoHashMapUnmanaged(u64, TempId),
    stack: std.ArrayList(Task),
    items: std.ArrayList(TempId),

    fn init(gpa: std.mem.Allocator, pool: *TempExprPool) Rewriter {
        assert(pool.nodes.items.len < invalid_id);
        assert(pool.buckets.items.len == @as(usize, pool.mask) + 1);
        return .{ .gpa = gpa, .pool = pool, .memo = .empty, .stack = .empty, .items = .empty };
    }

    fn deinit(self: *Rewriter) void {
        assert(self.pool.nodes.items.len < invalid_id);
        assert(self.pool.buckets.items.len == @as(usize, self.pool.mask) + 1);
        self.memo.deinit(self.gpa);
        self.stack.deinit(self.gpa);
        self.items.deinit(self.gpa);
    }

    fn key(self: *const Rewriter, op: RewriteOp, node: TempId) u64 {
        assert(node < self.pool.nodes.items.len);
        assert(self.pool.nodes.items.len < invalid_id);
        return (@as(u64, @backingInt(op)) << 32) | node;
    }

    fn get(self: *const Rewriter, op: RewriteOp, node: TempId) ?TempId {
        assert(node < self.pool.nodes.items.len);
        const result = self.memo.get(self.key(op, node)) orelse return null;
        assert(result < self.pool.nodes.items.len);
        return result;
    }

    fn run(self: *Rewriter, op: RewriteOp, root: TempId) Error!TempId {
        assert(self.stack.items.len == 0);
        try self.stack.append(self.gpa, .{ .op = op, .node = root });
        var steps: u32 = 0;
        while (self.stack.items.len > 0) : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            const top = self.stack.items[self.stack.items.len - 1];
            if (self.memo.contains(self.key(top.op, top.node))) {
                _ = self.stack.pop();
                continue;
            }
            switch (try self.step(top)) {
                .done => |result| {
                    try self.memo.put(self.gpa, self.key(top.op, top.node), result);
                    _ = self.stack.pop();
                },
                .need => |sub| try self.stack.append(self.gpa, sub),
            }
        }
        assert(self.stack.items.len == 0);
        return self.get(op, root).?;
    }

    fn step(self: *Rewriter, t: Task) Error!Step {
        assert(t.node < self.pool.nodes.items.len);
        assert(self.stack.items.len > 0);
        return switch (t.op) {
            .pos, .neg => self.step_negation(t),
            .simp => self.step_simp(t.node),
            .alw => self.step_always(t.node),
            .evt => self.step_eventually(t.node),
        };
    }

    /// Maps the kids of `x` through `first` (then `second`, when given) into `items`;
    /// returns the first missing sub-task instead when a result is not memoised yet.
    fn map_kids(self: *Rewriter, x: TempId, first: RewriteOp, second: ?RewriteOp) Error!?Task {
        assert(x < self.pool.nodes.items.len);
        assert(self.pool.node(x).kind == .and_op or self.pool.node(x).kind == .or_op);
        self.items.clearRetainingCapacity();
        for (self.pool.kids_of(x)) |kid| {
            const mid = self.get(first, kid) orelse return .{ .op = first, .node = kid };
            var result = mid;
            if (second) |op2| {
                result = self.get(op2, mid) orelse return .{ .op = op2, .node = mid };
            }
            try self.items.append(self.gpa, result);
        }
        return null;
    }

    fn step_negation(self: *Rewriter, t: Task) Error!Step {
        const pool = self.pool;
        const neg = t.op == .neg;
        const n = pool.node(t.node);
        assert(t.op == .pos or t.op == .neg);
        if (n.level <= level_action) {
            return .{ .done = if (neg) try pool.negate(self.gpa, t.node) else t.node };
        }
        switch (n.kind) {
            .not_op => {
                const flip: RewriteOp = if (neg) .pos else .neg;
                const r = self.get(flip, n.a) orelse
                    return .{ .need = .{ .op = flip, .node = n.a } };
                return .{ .done = r };
            },
            .and_op, .or_op => {
                if (try self.map_kids(t.node, t.op, null)) |sub| return .{ .need = sub };
                const is_and = (n.kind == .and_op) != neg;
                return .{ .done = try pool.junction(self.gpa, is_and, self.items.items) };
            },
            .always, .eventually => {
                const r = self.get(t.op, n.a) orelse
                    return .{ .need = .{ .op = t.op, .node = n.a } };
                if ((n.kind == .always) != neg) return .{ .done = try pool.always(self.gpa, r) };
                return .{ .done = try pool.eventually(self.gpa, r) };
            },
            .bool_const, .atom => unreachable,
        }
    }

    fn step_simp(self: *Rewriter, x: TempId) Error!Step {
        const n = self.pool.node(x);
        assert(n.kind != .not_op or n.level <= level_action);
        if (n.level <= level_action) return .{ .done = x };
        switch (n.kind) {
            .and_op, .or_op => {
                if (try self.map_kids(x, .simp, null)) |sub| return .{ .need = sub };
                const is_and = n.kind == .and_op;
                return .{ .done = try self.pool.junction(self.gpa, is_and, self.items.items) };
            },
            .always, .eventually => {
                const a = self.get(.simp, n.a) orelse
                    return .{ .need = .{ .op = .simp, .node = n.a } };
                const op: RewriteOp = if (n.kind == .always) .alw else .evt;
                const r = self.get(op, a) orelse return .{ .need = .{ .op = op, .node = a } };
                return .{ .done = r };
            },
            .bool_const, .atom, .not_op => return .{ .done = x },
        }
    }

    /// `simp([]a)`: collapses `[][]p = []p` (matching TLC `LNAll.simplify`).
    fn step_always(self: *Rewriter, a: TempId) Error!Step {
        const pool = self.pool;
        const n = pool.node(a);
        assert(n.kind != .not_op or n.level <= level_action);
        assert(a < pool.nodes.items.len);
        if (n.kind == .always) return .{ .done = a };
        return .{ .done = try pool.always(self.gpa, a) };
    }

    /// `simp(<>a)`: collapses `<><>p = <>p` (matching TLC `LNEven.simplify`).
    fn step_eventually(self: *Rewriter, a: TempId) Error!Step {
        const pool = self.pool;
        const n = pool.node(a);
        assert(n.kind != .not_op or n.level <= level_action);
        assert(a < pool.nodes.items.len);
        if (n.kind == .eventually) return .{ .done = a };
        return .{ .done = try pool.eventually(self.gpa, a) };
    }
};

// ---- disjunctive normal form ----

const DnfItem = struct {
    start: u32,
    lits: u32,
    pending: u32,
};

/// Iterative DNF expansion over temporal-level junctions. Each work item is a partial clause:
/// settled literals followed by pending formulas; the first pending formula is expanded.
/// LIFO order with reversed disjunct pushes emits clauses in left-to-right lexicographic order.
const Dnf = struct {
    arena: std.ArrayList(TempId) = .empty,
    work: std.ArrayList(DnfItem) = .empty,
    clause_lits: std.ArrayList(TempId) = .empty,
    clauses: std.ArrayList(Range) = .empty,

    fn deinit(self: *Dnf, gpa: std.mem.Allocator) void {
        assert(self.clauses.items.len <= dnf_clauses_max);
        assert(self.arena.items.len <= arena_max);
        self.arena.deinit(gpa);
        self.work.deinit(gpa);
        self.clause_lits.deinit(gpa);
        self.clauses.deinit(gpa);
    }

    fn clause(self: *const Dnf, index: u32) []const TempId {
        assert(index < self.clauses.items.len);
        const r = self.clauses.items[index];
        assert(r.start + r.len <= self.clause_lits.items.len);
        return self.clause_lits.items[r.start..][0..r.len];
    }

    fn expand(
        self: *Dnf,
        gpa: std.mem.Allocator,
        pool: *const TempExprPool,
        root: TempId,
    ) Error!void {
        assert(root < pool.nodes.items.len);
        assert(self.work.items.len == 0);
        try self.arena.append(gpa, root);
        try self.work.append(gpa, .{ .start = 0, .lits = 0, .pending = 1 });
        var steps: u32 = 0;
        while (self.work.pop()) |item| : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            if (self.arena.items.len >= arena_max) return error.FormulaTooLarge;
            if (item.pending == 0) {
                try self.emit(gpa, item);
            } else {
                try self.expand_first(gpa, pool, item);
            }
        }
        assert(self.work.items.len == 0);
    }

    fn emit(self: *Dnf, gpa: std.mem.Allocator, item: DnfItem) Error!void {
        assert(item.pending == 0);
        assert(item.start + item.lits <= self.arena.items.len);
        if (self.clauses.items.len >= dnf_clauses_max) return error.FormulaTooLarge;
        const start: u32 = @intCast(self.clause_lits.items.len);
        try self.clause_lits.appendSlice(gpa, self.arena.items[item.start..][0..item.lits]);
        try self.clauses.append(gpa, .{ .start = start, .len = item.lits });
    }

    fn expand_first(
        self: *Dnf,
        gpa: std.mem.Allocator,
        pool: *const TempExprPool,
        item: DnfItem,
    ) Error!void {
        assert(item.pending > 0);
        assert(item.start + item.lits + item.pending <= self.arena.items.len);
        const f = self.arena.items[item.start + item.lits];
        const n = pool.node(f);
        if (n.kind == .bool_const) {
            if (n.a == 1) try self.push_replaced(gpa, item, &.{});
            return;
        }
        if (n.level == level_temporal and n.kind == .or_op) {
            if ((item.lits > 0 or item.pending > 1) and streett_pair(pool, f) != null) {
                try self.work.append(gpa, .{
                    .start = item.start,
                    .lits = item.lits + 1,
                    .pending = item.pending - 1,
                });
                return;
            }
            const kids = pool.kids_of(f);
            var k: usize = kids.len;
            while (k > 0) {
                k -= 1;
                try self.push_replaced(gpa, item, kids[k..][0..1]);
            }
            return;
        }
        if (n.level == level_temporal and n.kind == .and_op) {
            try self.push_replaced(gpa, item, pool.kids_of(f));
            return;
        }
        try self.work.append(gpa, .{
            .start = item.start,
            .lits = item.lits + 1,
            .pending = item.pending - 1,
        });
    }

    /// Pushes a copy of `item` with its first pending formula replaced by `repl`.
    /// `repl` must not alias the arena.
    fn push_replaced(
        self: *Dnf,
        gpa: std.mem.Allocator,
        item: DnfItem,
        repl: []const TempId,
    ) Error!void {
        assert(item.pending > 0);
        assert(!aliases(self.arena.items, repl));
        const rest = item.pending - 1;
        const total: u32 = item.lits + @as(u32, @intCast(repl.len)) + rest;
        try self.arena.ensureUnusedCapacity(gpa, total);
        const start: u32 = @intCast(self.arena.items.len);
        const src = self.arena.items;
        self.arena.appendSliceAssumeCapacity(src[item.start..][0..item.lits]);
        self.arena.appendSliceAssumeCapacity(repl);
        self.arena.appendSliceAssumeCapacity(src[item.start + item.lits + 1 ..][0..rest]);
        assert(self.arena.items.len == start + total);
        try self.work.append(gpa, .{
            .start = start,
            .lits = item.lits,
            .pending = total - item.lits,
        });
    }
};

// ---- possible error models and tableau ----

/// A Streett fairness pair `<>[]ea_body \/ []<>ae_body` (e.g. `SF_v(A)`), checked by
/// iterative SCC pruning instead of `2^k` DNF expansion.
pub const StreettPair = struct {
    ea_body: TempId,
    ae_body: TempId,
};

/// One disjunct of the negated property: a fair, violating behaviour must satisfy every
/// `[]<>` state constraint (`ae_state`), every `[]<>` action constraint (`ae_action`), every
/// `<>[]` constraint (`ea`, sorted), and every Streett pair (`streett`) in a cycle, plus the
/// group's tableau formula.
pub const Pem = struct {
    group: u32,
    ae_state: Range,
    ae_action: Range,
    ea: Range,
    streett: Range = .{},
};

pub const FormKind = enum(u8) {
    pred,
    and_op,
    or_op,
    always,
    eventually,
};

pub const Particle = struct {
    /// Non-temporal formulas (TempIds in `Tableau.pred_ids`) that the state must satisfy.
    preds: Range,
    /// Formulas (indices in `Tableau.next_forms`) that the next particle must satisfy.
    next: Range,
    /// Successor particle indices (in `Tableau.succ_ids`).
    succ: Range,
    /// Offset of this particle's `2 * words` bitset words in `Tableau.bits` (set ++ next).
    bits: u32,
};

pub const Tableau = struct {
    form_ids: std.ArrayList(TempId) = .empty,
    form_kinds: std.ArrayList(FormKind) = .empty,
    form_kid_ranges: std.ArrayList(Range) = .empty,
    form_kids: std.ArrayList(u32) = .empty,
    /// (eventually form, body form) pairs: a fair cycle must fulfil every promise.
    promises: std.ArrayList([2]u32) = .empty,
    init: std.ArrayList(u32) = .empty,
    particles: std.ArrayList(Particle) = .empty,
    pred_ids: std.ArrayList(TempId) = .empty,
    next_forms: std.ArrayList(u32) = .empty,
    succ_ids: std.ArrayList(u32) = .empty,
    bits: std.ArrayList(u64) = .empty,
    words: u32 = 0,

    pub fn deinit(self: *Tableau, gpa: std.mem.Allocator) void {
        assert(self.form_ids.items.len == self.form_kinds.items.len);
        assert(self.particles.items.len <= particles_max + 1);
        self.form_ids.deinit(gpa);
        self.form_kinds.deinit(gpa);
        self.form_kid_ranges.deinit(gpa);
        self.form_kids.deinit(gpa);
        self.promises.deinit(gpa);
        self.init.deinit(gpa);
        self.particles.deinit(gpa);
        self.pred_ids.deinit(gpa);
        self.next_forms.deinit(gpa);
        self.succ_ids.deinit(gpa);
        self.bits.deinit(gpa);
    }

    pub fn particle_count(self: *const Tableau) u32 {
        assert(self.particles.items.len <= particles_max + 1);
        assert(self.form_ids.items.len > 0);
        return @intCast(self.particles.items.len);
    }

    pub fn has_form(self: *const Tableau, particle: u32, form: u32) bool {
        assert(particle < self.particles.items.len);
        assert(form < self.form_ids.items.len);
        const base = self.particles.items[particle].bits;
        const word = self.bits.items[base + form / 64];
        return (word >> @intCast(form % 64)) & 1 == 1;
    }

    pub fn preds_of(self: *const Tableau, particle: u32) []const TempId {
        assert(particle < self.particles.items.len);
        const r = self.particles.items[particle].preds;
        assert(r.start + r.len <= self.pred_ids.items.len);
        return self.pred_ids.items[r.start..][0..r.len];
    }

    pub fn succ_of(self: *const Tableau, particle: u32) []const u32 {
        assert(particle < self.particles.items.len);
        const r = self.particles.items[particle].succ;
        assert(r.start + r.len <= self.succ_ids.items.len);
        return self.succ_ids.items[r.start..][0..r.len];
    }

    fn kids_of_form(self: *const Tableau, form: u32) []const u32 {
        assert(form < self.form_kid_ranges.items.len);
        const r = self.form_kid_ranges.items[form];
        assert(r.start + r.len <= self.form_kids.items.len);
        return self.form_kids.items[r.start..][0..r.len];
    }
};

pub const Group = struct {
    tf: TempId,
    tableau: Tableau,
};

/// Result of `normalize_temporal`: tableau groups (one per distinct residual formula) and PEMs.
pub const Normalized = struct {
    root: TempId = invalid_id,
    lits: std.ArrayList(TempId) = .empty,
    streett: std.ArrayList(StreettPair) = .empty,
    pems: std.ArrayList(Pem) = .empty,
    groups: std.ArrayList(Group) = .empty,

    pub fn deinit(self: *Normalized, gpa: std.mem.Allocator) void {
        assert(self.lits.items.len < invalid_id);
        assert(self.pems.items.len >= self.groups.items.len);
        for (self.groups.items) |*g| g.tableau.deinit(gpa);
        self.lits.deinit(gpa);
        self.streett.deinit(gpa);
        self.pems.deinit(gpa);
        self.groups.deinit(gpa);
    }

    /// Number of tableau branches (0 = nothing to check).
    pub fn branch_count(self: *const Normalized) u32 {
        assert(self.groups.items.len <= self.pems.items.len);
        assert(self.groups.items.len < invalid_id);
        return @intCast(self.groups.items.len);
    }

    /// Whether the negated temporal formula simplified to FALSE (tautology -> TLC exit 77).
    pub fn is_tautology(self: *const Normalized, pool: *const TempExprPool) bool {
        assert(self.groups.items.len <= self.pems.items.len);
        if (self.root == invalid_id or self.groups.items.len != 0) return false;
        const n = pool.node(self.root);
        assert(n.level <= level_temporal);
        return n.kind == .bool_const and n.a == 0;
    }

    pub fn range_lits(self: *const Normalized, r: Range) []const TempId {
        assert(r.start + r.len <= self.lits.items.len);
        assert(r.len < invalid_id);
        return self.lits.items[r.start..][0..r.len];
    }

    pub fn range_streett(self: *const Normalized, r: Range) []const StreettPair {
        assert(r.start + r.len <= self.streett.items.len);
        assert(r.len < invalid_id);
        return self.streett.items[r.start..][0..r.len];
    }
};

/// Normalises `fairness /\ ~(properties)` into PEMs and tableau groups.
/// Returns an empty result (zero branches) when there are no properties.
pub fn normalize_temporal(
    gpa: std.mem.Allocator,
    pool: *TempExprPool,
    fairness: []const TempId,
    properties: []const TempId,
) Error!Normalized {
    assert(!aliases(pool.scratch.items, fairness));
    assert(!aliases(pool.scratch.items, properties));
    var norm: Normalized = .{};
    errdefer norm.deinit(gpa);
    if (properties.len == 0) return norm;

    const whole = try whole_formula(gpa, pool, fairness, properties);
    var rw = Rewriter.init(gpa, pool);
    defer rw.deinit();
    const nnf = try rw.run(.pos, whole);
    norm.root = try rw.run(.simp, nnf);

    var dnf: Dnf = .{};
    defer dnf.deinit(gpa);
    try dnf.expand(gpa, pool, norm.root);

    var scratch: std.ArrayList(TempId) = .empty;
    defer scratch.deinit(gpa);
    var index: u32 = 0;
    while (index < dnf.clauses.items.len) : (index += 1) {
        try add_clause(gpa, pool, &norm, dnf.clause(index), &scratch);
    }
    for (norm.groups.items) |*g| {
        g.tableau = try build_tableau(gpa, pool, g.tf);
    }
    assert(norm.pems.items.len == dnf.clauses.items.len);
    return norm;
}

fn whole_formula(
    gpa: std.mem.Allocator,
    pool: *TempExprPool,
    fairness: []const TempId,
    properties: []const TempId,
) Error!TempId {
    assert(properties.len > 0);
    assert(properties.len < invalid_id);
    var negs: std.ArrayList(TempId) = .empty;
    defer negs.deinit(gpa);
    for (properties) |p| try negs.append(gpa, try pool.negate(gpa, p));
    const violated = try pool.junction(gpa, false, negs.items);
    const fair = try pool.junction(gpa, true, fairness);
    return pool.conj2(gpa, fair, violated);
}

const PemSlot = enum(u8) { ae_state, ae_action, ea };

const SlotHit = struct {
    slot: PemSlot,
    body: TempId,
};

/// Classifies a DNF literal as a `[]<>p`/`<>[]p` constraint over a non-temporal `p`.
fn pem_slot(pool: *const TempExprPool, c: TempId) ?SlotHit {
    const n = pool.node(c);
    assert(n.level <= level_temporal);
    if (n.kind != .always and n.kind != .eventually) return null;
    const inner = pool.node(n.a);
    if (n.kind == .always and inner.kind == .eventually) {
        const lvl = pool.level(inner.a);
        if (lvl > level_action) return null;
        const slot: PemSlot = if (lvl <= level_state) .ae_state else .ae_action;
        return .{ .slot = slot, .body = inner.a };
    }
    if (n.kind == .eventually and inner.kind == .always) {
        if (pool.level(inner.a) > level_action) return null;
        return .{ .slot = .ea, .body = inner.a };
    }
    assert(n.level == level_temporal);
    return null;
}

fn collect_slot(
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    norm: *Normalized,
    lits: []const TempId,
    slot: PemSlot,
) Error!Range {
    assert(lits.len < invalid_id);
    assert(norm.lits.items.len < invalid_id);
    const start: u32 = @intCast(norm.lits.items.len);
    for (lits) |c| {
        const hit = pem_slot(pool, c) orelse continue;
        if (hit.slot == slot) try norm.lits.append(gpa, hit.body);
    }
    const len: u32 = @intCast(norm.lits.items.len - start);
    if (slot == .ea) {
        std.mem.sort(TempId, norm.lits.items[start..][0..len], {}, std.sort.asc(TempId));
    }
    return .{ .start = start, .len = len };
}

/// Recognises a 2-way Streett disjunction `<>[]p \/ []<>q` over non-temporal `p, q`.
fn streett_pair(pool: *const TempExprPool, c: TempId) ?StreettPair {
    const n = pool.node(c);
    assert(n.level <= level_temporal);
    if (n.level != level_temporal or n.kind != .or_op) return null;
    const kids = pool.kids_of(c);
    if (kids.len != 2) return null;
    const h0 = pem_slot(pool, kids[0]) orelse return null;
    const h1 = pem_slot(pool, kids[1]) orelse return null;
    if (h0.slot == .ea and h1.slot != .ea) return .{ .ea_body = h0.body, .ae_body = h1.body };
    if (h1.slot == .ea and h0.slot != .ea) return .{ .ea_body = h1.body, .ae_body = h0.body };
    return null;
}

fn collect_streett(
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    norm: *Normalized,
    lits: []const TempId,
) Error!Range {
    assert(lits.len < invalid_id);
    assert(norm.streett.items.len < invalid_id);
    const start: u32 = @intCast(norm.streett.items.len);
    for (lits) |c| {
        if (streett_pair(pool, c)) |sp| try norm.streett.append(gpa, sp);
    }
    return .{ .start = start, .len = @intCast(norm.streett.items.len - start) };
}

fn add_clause(
    gpa: std.mem.Allocator,
    pool: *TempExprPool,
    norm: *Normalized,
    lits: []const TempId,
    tfs: *std.ArrayList(TempId),
) Error!void {
    assert(!aliases(pool.scratch.items, lits));
    assert(!aliases(tfs.items, lits));
    var pem: Pem = .{ .group = 0, .ae_state = .{}, .ae_action = .{}, .ea = .{} };
    pem.ae_state = try collect_slot(gpa, pool, norm, lits, .ae_state);
    pem.ae_action = try collect_slot(gpa, pool, norm, lits, .ae_action);
    pem.ea = try collect_slot(gpa, pool, norm, lits, .ea);
    pem.streett = try collect_streett(gpa, pool, norm, lits);
    tfs.clearRetainingCapacity();
    for (lits) |c| {
        if (pem_slot(pool, c) != null or streett_pair(pool, c) != null) continue;
        if (try has_action(gpa, pool, c)) return error.ActionOutsideFairness;
        try tfs.append(gpa, c);
    }
    const tf = try pool.junction(gpa, true, tfs.items);
    var group: u32 = 0;
    while (group < norm.groups.items.len) : (group += 1) {
        if (norm.groups.items[group].tf == tf) break;
    }
    if (group == norm.groups.items.len) {
        try norm.groups.append(gpa, .{ .tf = tf, .tableau = .{} });
    }
    pem.group = group;
    try norm.pems.append(gpa, pem);
}

fn has_action(gpa: std.mem.Allocator, pool: *const TempExprPool, root: TempId) Error!bool {
    assert(root < pool.nodes.items.len);
    var stack: std.ArrayList(TempId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, root);
    var steps: u32 = 0;
    while (stack.pop()) |x| : (steps += 1) {
        if (steps >= steps_max) return error.StepLimitExceeded;
        const n = pool.node(x);
        switch (n.kind) {
            .atom => if (n.level == level_action) return true,
            .not_op, .always, .eventually => try stack.append(gpa, n.a),
            .and_op, .or_op => try stack.appendSlice(gpa, pool.kids_of(x)),
            .bool_const => {},
        }
    }
    assert(stack.items.len == 0);
    return false;
}

fn build_tableau(gpa: std.mem.Allocator, pool: *const TempExprPool, root: TempId) Error!Tableau {
    assert(root < pool.nodes.items.len);
    var tab: Tableau = .{};
    errdefer tab.deinit(gpa);
    try collect_forms(gpa, pool, &tab, root);
    var builder: TableauBuilder = .{ .gpa = gpa, .pool = pool, .tab = &tab };
    defer builder.deinit();
    try builder.cover(&[_]u32{0});
    try tab.init.appendSlice(gpa, builder.out.items);
    var i: u32 = 0;
    while (i < tab.particles.items.len) : (i += 1) {
        const r = tab.particles.items[i].next;
        try builder.cover(tab.next_forms.items[r.start..][0..r.len]);
        const start: u32 = @intCast(tab.succ_ids.items.len);
        try tab.succ_ids.appendSlice(gpa, builder.out.items);
        tab.particles.items[i].succ = .{ .start = start, .len = @intCast(builder.out.items.len) };
    }
    assert(tab.init.items.len > 0 or tab.particles.items.len == 0);
    return tab;
}

/// Collects the temporal closure of `root` in recursive pre-order (with an explicit stack) and
/// records each form's kind, kids and the tableau's promises.
fn collect_forms(
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    tab: *Tableau,
    root: TempId,
) Error!void {
    assert(tab.form_ids.items.len == 0);
    var index_of: std.AutoHashMapUnmanaged(TempId, u32) = .empty;
    defer index_of.deinit(gpa);
    var stack: std.ArrayList(TempId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, root);
    while (stack.pop()) |x| {
        if (index_of.contains(x)) continue;
        try index_of.put(gpa, x, @intCast(tab.form_ids.items.len));
        try tab.form_ids.append(gpa, x);
        const n = pool.node(x);
        if (n.level != level_temporal) continue;
        if (n.kind == .always or n.kind == .eventually) try stack.append(gpa, n.a);
        if (n.kind == .and_op or n.kind == .or_op) {
            const kids = pool.kids_of(x);
            var k: usize = kids.len;
            while (k > 0) {
                k -= 1;
                try stack.append(gpa, kids[k]);
            }
        }
    }
    for (tab.form_ids.items, 0..) |x, form| {
        const n = pool.node(x);
        assert(n.kind != .not_op or n.level <= level_action);
        const kind: FormKind = if (n.level != level_temporal) .pred else switch (n.kind) {
            .and_op => .and_op,
            .or_op => .or_op,
            .always => .always,
            .eventually => .eventually,
            .bool_const, .atom, .not_op => .pred,
        };
        try tab.form_kinds.append(gpa, kind);
        const start: u32 = @intCast(tab.form_kids.items.len);
        if (kind == .and_op or kind == .or_op) {
            for (pool.kids_of(x)) |kid| try tab.form_kids.append(gpa, index_of.get(kid).?);
        }
        if (kind == .always or kind == .eventually) {
            const body = index_of.get(n.a).?;
            try tab.form_kids.append(gpa, body);
            if (kind == .eventually) try tab.promises.append(gpa, .{ @intCast(form), body });
        }
        const len: u32 = @intCast(tab.form_kids.items.len - start);
        try tab.form_kid_ranges.append(gpa, .{ .start = start, .len = len });
    }
    tab.words = @intCast((tab.form_ids.items.len + 63) / 64);
}

const CoverItem = struct {
    todo: Range,
    set: Range,
    next: Range,
};

/// Builds particles: closed sets of forms plus the forms required of the next particle.
const TableauBuilder = struct {
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    tab: *Tableau,
    work: std.ArrayList(u32) = .empty,
    items: std.ArrayList(CoverItem) = .empty,
    out: std.ArrayList(u32) = .empty,
    key: std.ArrayList(u64) = .empty,
    heads: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    chain: std.ArrayList(u32) = .empty,

    fn deinit(self: *TableauBuilder) void {
        assert(self.chain.items.len <= self.tab.particles.items.len);
        assert(self.tab.particles.items.len <= particles_max + 1);
        self.work.deinit(self.gpa);
        self.items.deinit(self.gpa);
        self.out.deinit(self.gpa);
        self.key.deinit(self.gpa);
        self.heads.deinit(self.gpa);
        self.chain.deinit(self.gpa);
    }

    fn slice(self: *const TableauBuilder, r: Range) []const u32 {
        assert(r.start + r.len <= self.work.items.len);
        assert(r.len < invalid_id);
        return self.work.items[r.start..][0..r.len];
    }

    /// Expands `start` (consumed from its end) into the particles that satisfy it; their
    /// de-duplicated indices land in `out` in expansion order.
    fn cover(self: *TableauBuilder, start: []const u32) Error!void {
        assert(self.items.items.len == 0);
        assert(start.len < invalid_id);
        self.work.clearRetainingCapacity();
        self.out.clearRetainingCapacity();
        try self.work.appendSlice(self.gpa, start);
        const todo: Range = .{ .start = 0, .len = @intCast(start.len) };
        try self.items.append(self.gpa, .{ .todo = todo, .set = .{}, .next = .{} });
        var steps: u32 = 0;
        while (self.items.pop()) |item| : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            if (self.work.items.len >= arena_max) return error.TableauTooLarge;
            if (item.todo.len == 0) {
                if (self.is_locally_consistent(item)) {
                    const id = try self.add_particle(item);
                    if (std.mem.indexOfScalar(u32, self.out.items, id) == null) {
                        try self.out.append(self.gpa, id);
                    }
                }
            } else {
                try self.expand(item);
            }
        }
        assert(self.items.items.len == 0);
    }

    fn pick_todo(self: *const TableauBuilder, todo: []const u32) usize {
        assert(todo.len > 0);
        assert(self.tab.form_kinds.items.len == self.tab.form_ids.items.len);
        for (todo, 0..) |f, idx| {
            const k = self.tab.form_kinds.items[f];
            if (k == .pred or k == .and_op or k == .always) return idx;
        }
        return 0;
    }

    fn is_locally_consistent(self: *const TableauBuilder, item: CoverItem) bool {
        assert(item.todo.len == 0);
        const set = self.slice(item.set);
        assert(set.len <= self.tab.form_ids.items.len);
        for (set) |f| {
            if (self.tab.form_kinds.items[f] != .pred) continue;
            const n = self.pool.node(self.tab.form_ids.items[f]);
            if (n.kind != .not_op) continue;
            for (set) |g| {
                if (self.tab.form_ids.items[g] == n.a) return false;
            }
        }
        return true;
    }

    fn expand(self: *TableauBuilder, item: CoverItem) Error!void {
        assert(item.todo.len > 0);
        const todo = self.slice(item.todo);
        const pick = self.pick_todo(todo);
        const f = todo[pick];
        const set = self.slice(item.set);
        assert(f < self.tab.form_ids.items.len);
        if (std.mem.indexOfScalar(u32, set, f) != null) {
            return self.push(item, pick, &.{}, null, null);
        }
        const kids = self.tab.kids_of_form(f);
        switch (self.tab.form_kinds.items[f]) {
            .pred => try self.push(item, pick, &.{}, f, null),
            .and_op => try self.push(item, pick, kids, f, null),
            .always => try self.push(item, pick, kids, f, f),
            .or_op => try self.expand_or(item, pick, f, kids, set, todo),
            .eventually => try self.expand_eventually(item, pick, f, kids, set, todo),
        }
    }

    fn expand_or(
        self: *TableauBuilder,
        item: CoverItem,
        pick: usize,
        f: u32,
        kids: []const u32,
        set: []const u32,
        todo: []const u32,
    ) Error!void {
        assert(kids.len > 0);
        assert(self.tab.form_kinds.items[f] == .or_op);
        for (kids) |kid| {
            if (std.mem.indexOfScalar(u32, set, kid) != null or
                std.mem.indexOfScalar(u32, todo, kid) != null)
            {
                return self.push(item, pick, &.{}, f, null);
            }
        }
        var k: usize = kids.len;
        while (k > 0) {
            k -= 1;
            try self.push(item, pick, kids[k..][0..1], f, null);
        }
    }

    fn expand_eventually(
        self: *TableauBuilder,
        item: CoverItem,
        pick: usize,
        f: u32,
        kids: []const u32,
        set: []const u32,
        todo: []const u32,
    ) Error!void {
        assert(kids.len == 1);
        assert(self.tab.form_kinds.items[f] == .eventually);
        if (std.mem.indexOfScalar(u32, set, kids[0]) != null or
            std.mem.indexOfScalar(u32, todo, kids[0]) != null or
            std.mem.indexOfScalar(u32, self.slice(item.next), f) != null)
        {
            return self.push(item, pick, &.{}, f, null);
        }
        try self.push(item, pick, &.{}, f, f);
        try self.push(item, pick, kids, f, null);
    }

    /// Pushes `(todo \ pick ++ extra, set [+ add_f], next [+ promise])`.
    fn push(
        self: *TableauBuilder,
        item: CoverItem,
        pick: usize,
        extra: []const u32,
        add_f: ?u32,
        promise: ?u32,
    ) Error!void {
        assert(pick < item.todo.len);
        const add_len: u32 = if (add_f != null) 1 else 0;
        const extra_len: u32 = @intCast(extra.len);
        const rem_todo: u32 = item.todo.len - 1;
        const total = rem_todo + extra_len + item.set.len + add_len + item.next.len + 1;
        try self.work.ensureUnusedCapacity(self.gpa, total);
        const src = self.work.items;
        const todo_start: u32 = @intCast(self.work.items.len);
        const todo_src = src[item.todo.start..][0..item.todo.len];
        self.work.appendSliceAssumeCapacity(todo_src[0..pick]);
        self.work.appendSliceAssumeCapacity(todo_src[pick + 1 ..]);
        self.work.appendSliceAssumeCapacity(extra);
        const set_start: u32 = @intCast(self.work.items.len);
        self.work.appendSliceAssumeCapacity(src[item.set.start..][0..item.set.len]);
        if (add_f) |f| {
            assert(f < self.tab.form_ids.items.len);
            self.work.appendAssumeCapacity(f);
        }
        const next_start: u32 = @intCast(self.work.items.len);
        const next_src = src[item.next.start..][0..item.next.len];
        self.work.appendSliceAssumeCapacity(next_src);
        var next_len = item.next.len;
        if (promise) |p| {
            if (std.mem.indexOfScalar(u32, next_src, p) == null) {
                self.work.appendAssumeCapacity(p);
                next_len += 1;
            }
        }
        try self.items.append(self.gpa, .{
            .todo = .{ .start = todo_start, .len = rem_todo + extra_len },
            .set = .{ .start = set_start, .len = item.set.len + add_len },
            .next = .{ .start = next_start, .len = next_len },
        });
    }

    fn add_particle(self: *TableauBuilder, item: CoverItem) Error!u32 {
        const tab = self.tab;
        const words = tab.words;
        assert(words > 0);
        assert(item.todo.len == 0);
        try self.key.resize(self.gpa, words * 2);
        @memset(self.key.items, 0);
        const one: u64 = 1;
        for (self.slice(item.set)) |f| self.key.items[f / 64] |= one << @intCast(f % 64);
        for (self.slice(item.next)) |f| {
            self.key.items[words + f / 64] |= one << @intCast(f % 64);
        }
        var h: u64 = 0xCBF2_9CE4_8422_2325;
        for (self.key.items) |w| {
            h = (h ^ w) *% 0x0100_0000_01B3;
            h ^= h >> 31;
        }
        var cand: u32 = self.heads.get(h) orelse invalid_id;
        while (cand != invalid_id) : (cand = self.chain.items[cand]) {
            const base = tab.particles.items[cand].bits;
            const bits = tab.bits.items[base..][0 .. words * 2];
            if (std.mem.eql(u64, bits, self.key.items)) return cand;
        }
        if (tab.particles.items.len >= particles_max) return error.TableauTooLarge;
        return self.append_particle(item, h);
    }

    fn append_particle(self: *TableauBuilder, item: CoverItem, h: u64) Error!u32 {
        const tab = self.tab;
        const gpa = self.gpa;
        const id: u32 = @intCast(tab.particles.items.len);
        assert(self.chain.items.len == id);
        assert(self.key.items.len == tab.words * 2);
        const bits: u32 = @intCast(tab.bits.items.len);
        try tab.bits.appendSlice(gpa, self.key.items);
        const preds_start: u32 = @intCast(tab.pred_ids.items.len);
        for (self.slice(item.set)) |f| {
            if (tab.form_kinds.items[f] != .pred) continue;
            try tab.pred_ids.append(gpa, tab.form_ids.items[f]);
        }
        const next_start: u32 = @intCast(tab.next_forms.items.len);
        try tab.next_forms.appendSlice(gpa, self.slice(item.next));
        const preds_len: u32 = @intCast(tab.pred_ids.items.len - preds_start);
        try tab.particles.append(gpa, .{
            .preds = .{ .start = preds_start, .len = preds_len },
            .next = .{ .start = next_start, .len = item.next.len },
            .succ = .{},
            .bits = bits,
        });
        try self.chain.append(gpa, self.heads.get(h) orelse invalid_id);
        try self.heads.put(gpa, h, id);
        return id;
    }
};

// ---- graph evaluation interface ----

/// Evaluates formula atoms against the states of a `types.CsrGraph`. `atom_id` is the `ext_id`
/// the atom was registered with in the `TempExprPool`. `act_id` is the graph's action index for
/// the edge, or -1 for an implicit stuttering step (then `src_idx == dst_idx`).
pub const GraphEvaluator = struct {
    ctx: *const anyopaque,
    state_atom_fn: *const fn (ctx: *const anyopaque, state_idx: u32, atom_id: u32) EvalError!bool,
    action_atom_fn: *const fn (
        ctx: *const anyopaque,
        src_idx: u32,
        dst_idx: u32,
        act_id: i32,
        edge_csr: u32,
        atom_id: u32,
    ) EvalError!bool,
    enabled_angle_fn: *const fn (
        ctx: *const anyopaque,
        state_idx: u32,
        atom_id: u32,
    ) EvalError!bool,
    /// Optional precomputed 1-bit-per-state bitsets for `.state_pred` indexed by `ext_id`.
    state_bits: []const []const u64 = &.{},
    /// Optional precomputed 1-bit-per-state bitsets for `.enabled_angle` indexed by `ext_id`.
    enabled_bits: []const []const u64 = &.{},

    pub fn state_atom(self: GraphEvaluator, state_idx: u32, atom_id: u32) EvalError!bool {
        assert(state_idx < invalid_id);
        assert(atom_id < invalid_id);
        return self.state_atom_fn(self.ctx, state_idx, atom_id);
    }

    pub fn action_atom(
        self: GraphEvaluator,
        src: u32,
        dst: u32,
        act_id: i32,
        edge_csr: u32,
        atom_id: u32,
    ) EvalError!bool {
        assert(src < invalid_id);
        assert(dst < invalid_id);
        if (act_id < 0) assert(src == dst);
        return self.action_atom_fn(self.ctx, src, dst, act_id, edge_csr, atom_id);
    }

    pub fn enabled_angle(self: GraphEvaluator, state_idx: u32, atom_id: u32) EvalError!bool {
        assert(state_idx < invalid_id);
        assert(atom_id < invalid_id);
        return self.enabled_angle_fn(self.ctx, state_idx, atom_id);
    }
};

/// The state graph seen by liveness: de-duplicated successors plus a stuttering self-loop
/// (action -1) on every state that has no real self-loop.
pub const LiveGraph = struct {
    state_count: u32,
    edge_start: []u32,
    edge_to: []u32,
    edge_act: []i32,
    edge_csr: []u32,

    const EdgeMark = struct {
        src: u32,
        act: i32,
    };
    const multi_act_sentinel: i32 = std.math.minInt(i32);

    fn edge_pair_key(dst: u32, act: i32) u64 {
        assert(dst < invalid_id);
        assert(act > multi_act_sentinel);
        return (@as(u64, dst) << 32) | @as(u32, @bitCast(act));
    }

    fn has_multi_out_edge(csr: *const types.CsrGraph) bool {
        assert(csr.offsets.len == @as(usize, csr.state_count) + 1);
        assert(csr.state_count < invalid_id);
        var s: u32 = 0;
        while (s < csr.state_count) : (s += 1) {
            if (csr.offsets[s + 1] - csr.offsets[s] > 1) return true;
        }
        return false;
    }

    /// O(1) amortized dedup of `(s, dst, edge_act)`: single-action targets stay in `mark`,
    /// upgrading to `multi_seen` only when distinct actions target the same `(s, dst)`.
    fn is_dup_edge(
        gpa: std.mem.Allocator,
        mark: []EdgeMark,
        multi_seen: *std.AutoHashMapUnmanaged(u64, void),
        used_multi: *bool,
        s: u32,
        dst: u32,
        edge_act: i32,
    ) Error!bool {
        assert(dst < mark.len);
        assert(edge_act > multi_act_sentinel);
        const slot = &mark[dst];
        if (slot.src != s) {
            slot.* = .{ .src = s, .act = edge_act };
            return false;
        }
        if (slot.act == edge_act) return true;
        if (slot.act != multi_act_sentinel) {
            try multi_seen.put(gpa, edge_pair_key(dst, slot.act), {});
            try multi_seen.put(gpa, edge_pair_key(dst, edge_act), {});
            slot.act = multi_act_sentinel;
            used_multi.* = true;
            return false;
        }
        const gop = try multi_seen.getOrPut(gpa, edge_pair_key(dst, edge_act));
        return gop.found_existing;
    }

    pub fn build(gpa: std.mem.Allocator, csr: *const types.CsrGraph) Error!LiveGraph {
        csr.validate();
        const n = csr.state_count;
        assert(n < invalid_id);
        const keep_parallel = csr.sym_succ_rows.len > 0;
        const needs_dedup = !keep_parallel and has_multi_out_edge(csr);
        const mark: []EdgeMark = if (needs_dedup) try gpa.alloc(EdgeMark, n) else &.{};
        defer if (mark.len > 0) gpa.free(mark);
        if (mark.len > 0) @memset(mark, .{ .src = invalid_id, .act = 0 });
        var multi_seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer multi_seen.deinit(gpa);
        const edge_start = try gpa.alloc(u32, @as(usize, n) + 1);
        errdefer gpa.free(edge_start);
        var to: std.ArrayList(u32) = .empty;
        errdefer to.deinit(gpa);
        var act: std.ArrayList(i32) = .empty;
        errdefer act.deinit(gpa);
        var csr_ids: std.ArrayList(u32) = .empty;
        errdefer csr_ids.deinit(gpa);
        try to.ensureTotalCapacity(gpa, csr.edges.len + n);
        try act.ensureTotalCapacity(gpa, csr.edges.len + n);
        if (keep_parallel) try csr_ids.ensureTotalCapacity(gpa, csr.edges.len + n);
        var s: u32 = 0;
        while (s < n) : (s += 1) {
            edge_start[s] = @intCast(to.items.len);
            const start = csr.offsets[s];
            const end = csr.offsets[s + 1];
            const dedup_s = needs_dedup and (end - start > 1);
            var used_multi = false;
            var e: u32 = start;
            while (e < end) : (e += 1) {
                const t = csr.edges[e];
                const edge_act = csr.edge_acts[e];
                assert(t < n);
                if (dedup_s and try is_dup_edge(
                    gpa,
                    mark,
                    &multi_seen,
                    &used_multi,
                    s,
                    t,
                    edge_act,
                )) continue;
                to.appendAssumeCapacity(t);
                act.appendAssumeCapacity(edge_act);
                if (keep_parallel) csr_ids.appendAssumeCapacity(e);
            }
            if (used_multi) multi_seen.clearRetainingCapacity();
            to.appendAssumeCapacity(s);
            act.appendAssumeCapacity(-1);
            if (keep_parallel) csr_ids.appendAssumeCapacity(invalid_id);
        }
        edge_start[n] = @intCast(to.items.len);
        assert(edge_start[n] == act.items.len);
        const edge_to = try to.toOwnedSlice(gpa);
        errdefer gpa.free(edge_to);
        const edge_act = try act.toOwnedSlice(gpa);
        errdefer gpa.free(edge_act);
        const empty_u32: []u32 = &.{};
        return .{
            .state_count = n,
            .edge_start = edge_start,
            .edge_to = edge_to,
            .edge_act = edge_act,
            .edge_csr = if (keep_parallel) try csr_ids.toOwnedSlice(gpa) else empty_u32,
        };
    }

    pub fn deinit(self: *LiveGraph, gpa: std.mem.Allocator) void {
        assert(self.edge_start.len == @as(usize, self.state_count) + 1);
        assert(self.edge_to.len == self.edge_act.len);
        gpa.free(self.edge_start);
        gpa.free(self.edge_to);
        gpa.free(self.edge_act);
        if (self.edge_csr.len > 0) gpa.free(self.edge_csr);
        self.* = undefined;
    }

    pub fn edge_count(self: *const LiveGraph) u32 {
        assert(self.edge_to.len == self.edge_act.len);
        assert(self.edge_to.len < invalid_id);
        return @intCast(self.edge_to.len);
    }
};

/// A lasso-shaped counterexample over graph state indices.
pub const Counterexample = struct {
    states: []u32,
    /// The action leading into `states[i]`; -1 for the initial state or a stuttering step.
    actions: []i32,
    /// 0-based index of the state the cycle returns to, or -1 for "stuttering" at the last state.
    loop_to: i64,
    /// The action that closes the cycle back to `states[loop_to]`, or -1.
    loop_action: i32,

    pub fn deinit(self: *Counterexample, gpa: std.mem.Allocator) void {
        assert(self.states.len == self.actions.len);
        assert(self.loop_to < @as(i64, @intCast(self.states.len)));
        gpa.free(self.states);
        gpa.free(self.actions);
        self.* = undefined;
    }
};

pub const Verdict = union(enum) {
    satisfied,
    violated: Counterexample,
};

/// Per-worker liveness checker bound to a shared read-only `LiveGraph`.
pub const GroupRunner = struct {
    chk: Checker,

    pub fn init(
        gpa: std.mem.Allocator,
        pool: *const TempExprPool,
        csr: *const types.CsrGraph,
        live: *const LiveGraph,
        evaluator: GraphEvaluator,
    ) Error!GroupRunner {
        assert(live.state_count == csr.state_count);
        assert(pool.atoms.items.len < invalid_id);
        return .{ .chk = try Checker.init(gpa, pool, csr, live, evaluator) };
    }

    pub fn deinit(self: *GroupRunner) void {
        assert(self.chk.state_cache.len == self.chk.edge_cache.len);
        assert(self.chk.live.state_count == self.chk.csr.state_count);
        self.chk.deinit();
    }

    pub fn precheck_enabled(self: *GroupRunner) Error!void {
        assert(self.chk.state_cache.len == self.chk.pool.atoms.items.len);
        assert(self.chk.live.state_count == self.chk.csr.state_count);
        return self.chk.precheck_enabled();
    }

    pub fn check_group(
        self: *GroupRunner,
        norm: *const Normalized,
        group: u32,
    ) Error!?Counterexample {
        assert(group < norm.groups.items.len);
        assert(self.chk.live.state_count == self.chk.csr.state_count);
        return check_group_inner(&self.chk, norm, group);
    }
};

/// Checks the normalised temporal formula against `csr`; the first violating fair cycle wins.
pub fn check_liveness(
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    norm: *const Normalized,
    csr: *const types.CsrGraph,
    evaluator: GraphEvaluator,
) Error!Verdict {
    csr.validate();
    assert(norm.groups.items.len <= norm.pems.items.len);
    if (norm.groups.items.len == 0 or csr.state_count == 0) return .satisfied;
    var live = try LiveGraph.build(gpa, csr);
    defer live.deinit(gpa);
    var runner = try GroupRunner.init(gpa, pool, csr, &live, evaluator);
    defer runner.deinit();
    try runner.precheck_enabled();
    var group: u32 = 0;
    while (group < norm.groups.items.len) : (group += 1) {
        if (try runner.check_group(norm, group)) |cx| {
            assert(cx.states.len == cx.actions.len);
            assert(cx.states[0] < csr.state_count);
            return .{ .violated = cx };
        }
    }
    return .satisfied;
}

const EvalFrame = struct {
    node: TempId,
    next_kid: u32,
};

const Checker = struct {
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    csr: *const types.CsrGraph,
    evaluator: GraphEvaluator,
    live: *const LiveGraph,
    state_cache: []std.ArrayList(u8),
    edge_cache: []std.ArrayList(u8),
    eval_stack: std.ArrayList(EvalFrame),

    fn init(
        gpa: std.mem.Allocator,
        pool: *const TempExprPool,
        csr: *const types.CsrGraph,
        live: *const LiveGraph,
        evaluator: GraphEvaluator,
    ) Error!Checker {
        assert(pool.atoms.items.len < invalid_id);
        assert(live.state_count == csr.state_count);
        const atom_count = pool.atoms.items.len;
        const state_cache = try gpa.alloc(std.ArrayList(u8), atom_count);
        errdefer gpa.free(state_cache);
        const edge_cache = try gpa.alloc(std.ArrayList(u8), atom_count);
        @memset(state_cache, .empty);
        @memset(edge_cache, .empty);
        return .{
            .gpa = gpa,
            .pool = pool,
            .csr = csr,
            .evaluator = evaluator,
            .live = live,
            .state_cache = state_cache,
            .edge_cache = edge_cache,
            .eval_stack = .empty,
        };
    }

    fn deinit(self: *Checker) void {
        assert(self.state_cache.len == self.edge_cache.len);
        assert(self.state_cache.len == self.pool.atoms.items.len);
        for (self.state_cache) |*c| c.deinit(self.gpa);
        for (self.edge_cache) |*c| c.deinit(self.gpa);
        self.gpa.free(self.state_cache);
        self.gpa.free(self.edge_cache);
        self.eval_stack.deinit(self.gpa);
    }

    fn precomputed_bits(self: *const Checker, info: AtomInfo) ?[]const u64 {
        assert(self.live.state_count == self.csr.state_count);
        assert(info.kind != .action_pred);
        assert(info.ext_id < invalid_id);
        const table = switch (info.kind) {
            .state_pred => self.evaluator.state_bits,
            .enabled_angle => self.evaluator.enabled_bits,
            .action_pred => unreachable,
        };
        if (info.ext_id < table.len and table[info.ext_id].len > 0) {
            return table[info.ext_id];
        }
        return null;
    }

    /// Evaluates every fairness `ENABLED <<A>>_v` atom on every state up front (TLC's order).
    fn precheck_enabled(self: *Checker) Error!void {
        assert(self.state_cache.len == self.pool.atoms.items.len);
        assert(self.live.state_count == self.csr.state_count);
        for (self.pool.atoms.items, 0..) |info, index| {
            if (info.kind != .enabled_angle) continue;
            if (self.precomputed_bits(info) != null) continue;
            var s: u32 = 0;
            while (s < self.live.state_count) : (s += 1) {
                _ = try self.eval_state_atom(@intCast(index), info, s);
            }
        }
    }

    fn eval_atom(self: *Checker, atom_index: u32, state: u32, edge: ?u32) Error!bool {
        assert(atom_index < self.pool.atoms.items.len);
        assert(state < self.live.state_count);
        const info = self.pool.atoms.items[atom_index];
        if (info.kind == .action_pred) {
            const e = edge orelse return error.ActionInStatePosition;
            return self.eval_edge_atom(atom_index, info, state, e);
        }
        return self.eval_state_atom(atom_index, info, state);
    }

    fn packed_bytes(count: u32) usize {
        assert(count < invalid_id);
        const bytes = (@as(usize, count) + 3) / 4;
        assert(bytes * 4 >= count);
        return bytes;
    }

    fn get_2bit(buf: []const u8, idx: u32) u2 {
        const byte_idx: usize = @intCast(idx >> 2);
        assert(byte_idx < buf.len);
        const shift: u3 = @intCast((idx & 3) * 2);
        const val: u2 = @truncate(buf[byte_idx] >> shift);
        assert(shift <= 6);
        return val;
    }

    fn set_2bit(buf: []u8, idx: u32, val: u2) void {
        const byte_idx: usize = @intCast(idx >> 2);
        assert(byte_idx < buf.len);
        assert(idx < invalid_id);
        const shift: u3 = @intCast((idx & 3) * 2);
        const mask: u8 = @as(u8, 0b11) << shift;
        buf[byte_idx] = (buf[byte_idx] & ~mask) | (@as(u8, val) << shift);
    }

    fn eval_state_atom(self: *Checker, atom_index: u32, info: AtomInfo, state: u32) Error!bool {
        assert(info.kind != .action_pred);
        assert(state < self.live.state_count);
        if (self.precomputed_bits(info)) |bits| {
            const w: usize = @intCast(state >> 6);
            assert(w < bits.len);
            return (bits[w] & (@as(u64, 1) << @intCast(state & 63))) != 0;
        }
        const cache = &self.state_cache[atom_index];
        if (cache.items.len == 0) {
            try cache.resize(self.gpa, packed_bytes(self.live.state_count));
            @memset(cache.items, 0);
        }
        const hit = get_2bit(cache.items, state);
        if (hit != 0) return hit == 2;
        const value = switch (info.kind) {
            .state_pred => try self.evaluator.state_atom(state, info.ext_id),
            .enabled_angle => try self.evaluator.enabled_angle(state, info.ext_id),
            .action_pred => unreachable,
        };
        set_2bit(cache.items, state, if (value) 2 else 1);
        return value;
    }

    fn eval_edge_atom(
        self: *Checker,
        atom_index: u32,
        info: AtomInfo,
        state: u32,
        edge: u32,
    ) Error!bool {
        assert(info.kind == .action_pred);
        assert(edge >= self.live.edge_start[state]);
        assert(edge < self.live.edge_start[state + 1]);
        const cache = &self.edge_cache[atom_index];
        if (cache.items.len == 0) {
            try cache.resize(self.gpa, packed_bytes(self.live.edge_count()));
            @memset(cache.items, 0);
        }
        const hit = get_2bit(cache.items, edge);
        if (hit != 0) return hit == 2;
        const dst = self.live.edge_to[edge];
        const act = self.live.edge_act[edge];
        const csr_e = if (self.live.edge_csr.len > 0) self.live.edge_csr[edge] else invalid_id;
        const value = try self.evaluator.action_atom(state, dst, act, csr_e, info.ext_id);
        set_2bit(cache.items, edge, if (value) 2 else 1);
        return value;
    }

    /// Evaluates a non-temporal formula at `state` (and along `edge` for action atoms), with
    /// fast inline paths for leaf atoms/negations and a fixed stack for composite formulas.
    fn eval_pred(self: *Checker, root: TempId, state: u32, edge: ?u32) Error!bool {
        assert(self.pool.level(root) <= level_action);
        assert(state < self.live.state_count);
        const rn = self.pool.node(root);
        switch (rn.kind) {
            .bool_const => return rn.a == 1,
            .atom => return self.eval_atom(rn.a, state, edge),
            .not_op => {
                const sub = self.pool.node(rn.a);
                if (sub.kind == .atom) return !(try self.eval_atom(sub.a, state, edge));
                if (sub.kind == .bool_const) return sub.a == 0;
            },
            else => {},
        }
        return self.eval_pred_fast(root, state, edge);
    }

    fn eval_pred_fast(self: *Checker, root: TempId, state: u32, edge: ?u32) Error!bool {
        assert(self.pool.level(root) <= level_action);
        assert(state < self.live.state_count);
        var stack: [64]EvalFrame = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root, .next_kid = 0 };
        var last: bool = false;
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            const top = &stack[sp - 1];
            const n = self.pool.node(top.node);
            switch (n.kind) {
                .bool_const => {
                    last = n.a == 1;
                    sp -= 1;
                },
                .atom => {
                    last = try self.eval_atom(n.a, state, edge);
                    sp -= 1;
                },
                .not_op => if (top.next_kid == 0) {
                    if (sp == stack.len) return self.eval_pred_heap(root, state, edge);
                    top.next_kid = 1;
                    stack[sp] = .{ .node = n.a, .next_kid = 0 };
                    sp += 1;
                } else {
                    last = !last;
                    sp -= 1;
                },
                .and_op, .or_op => {
                    assert(n.kids_len >= 2);
                    const is_and = n.kind == .and_op;
                    const settled = top.next_kid > 0 and last != is_and;
                    if (settled or top.next_kid == n.kids_len) {
                        sp -= 1;
                    } else {
                        if (sp == stack.len) return self.eval_pred_heap(root, state, edge);
                        const kid = self.pool.kids.items[n.kids_start + top.next_kid];
                        top.next_kid += 1;
                        stack[sp] = .{ .node = kid, .next_kid = 0 };
                        sp += 1;
                    }
                },
                .always, .eventually => unreachable,
            }
        }
        return last;
    }

    fn eval_pred_heap(self: *Checker, root: TempId, state: u32, edge: ?u32) Error!bool {
        assert(self.pool.level(root) <= level_action);
        assert(state < self.live.state_count);
        self.eval_stack.clearRetainingCapacity();
        try self.eval_stack.append(self.gpa, .{ .node = root, .next_kid = 0 });
        var last: bool = false;
        var steps: u32 = 0;
        while (self.eval_stack.items.len > 0) : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            const top = &self.eval_stack.items[self.eval_stack.items.len - 1];
            const n = self.pool.node(top.node);
            switch (n.kind) {
                .bool_const => {
                    last = n.a == 1;
                    _ = self.eval_stack.pop();
                },
                .atom => {
                    last = try self.eval_atom(n.a, state, edge);
                    _ = self.eval_stack.pop();
                },
                .not_op => if (top.next_kid == 0) {
                    top.next_kid = 1;
                    try self.eval_stack.append(self.gpa, .{ .node = n.a, .next_kid = 0 });
                } else {
                    last = !last;
                    _ = self.eval_stack.pop();
                },
                .and_op, .or_op => {
                    assert(n.kids_len >= 2);
                    const is_and = n.kind == .and_op;
                    const settled = top.next_kid > 0 and last != is_and;
                    if (settled or top.next_kid == n.kids_len) {
                        _ = self.eval_stack.pop();
                    } else {
                        const kid = self.pool.kids.items[n.kids_start + top.next_kid];
                        top.next_kid += 1;
                        try self.eval_stack.append(self.gpa, .{ .node = kid, .next_kid = 0 });
                    }
                },
                .always, .eventually => unreachable,
            }
        }
        return last;
    }
};

/// Reachable (state, particle) pairs, with CSR adjacency built in BFS order.
/// For 1-particle self-looping tableaux (`p0 -> p0`) and 2-particle transient-init tableaux
/// (`p_init -> p_loop -> p_loop`), aliases `live` directly via a 2-bit state mask (`live_view`)
/// instead of duplicating CSR adjacency.
const Product = struct {
    p_count: u32,
    live_view: bool = false,
    has_inits: bool = false,
    init_part: u32 = 0,
    loop_part: u32 = 0,
    live: ?*const LiveGraph = null,
    init_ref: []const u32 = &.{},
    active_2bit: []u8 = &.{},
    n_state: std.ArrayList(u32) = .empty,
    n_part: std.ArrayList(u32) = .empty,
    adj_start: std.ArrayList(u32) = .empty,
    adj_to: std.ArrayList(u32) = .empty,
    adj_edge: std.ArrayList(u32) = .empty,
    init_nodes: std.ArrayList(u32) = .empty,

    fn deinit(self: *Product, gpa: std.mem.Allocator) void {
        assert(self.n_state.items.len == self.n_part.items.len);
        assert(self.adj_to.items.len == self.adj_edge.items.len);
        assert(!self.live_view or self.live != null);
        if (self.active_2bit.len > 0) gpa.free(self.active_2bit);
        self.n_state.deinit(gpa);
        self.n_part.deinit(gpa);
        self.adj_start.deinit(gpa);
        self.adj_to.deinit(gpa);
        self.adj_edge.deinit(gpa);
        self.init_nodes.deinit(gpa);
    }

    inline fn node_count(self: *const Product) u32 {
        if (self.live_view) {
            const lv = self.live.?;
            assert(lv.state_count < invalid_id);
            return lv.state_count;
        }
        assert(self.n_state.items.len == self.n_part.items.len);
        assert(self.n_state.items.len < invalid_id);
        return @intCast(self.n_state.items.len);
    }

    inline fn edge_count(self: *const Product) usize {
        if (self.live_view) {
            const lv = self.live.?;
            assert(lv.edge_to.len == lv.edge_act.len);
            return lv.edge_to.len;
        }
        assert(self.adj_to.items.len == self.adj_edge.items.len);
        return self.adj_to.items.len;
    }

    inline fn is_active(self: *const Product, n: u32) bool {
        assert(n < self.node_count());
        if (!self.live_view) return true;
        assert(self.active_2bit.len > 0);
        return Checker.get_2bit(self.active_2bit, n) >= 2;
    }

    inline fn is_loop_init(self: *const Product, n: u32) bool {
        assert(self.live_view and n < self.node_count());
        assert(self.active_2bit.len > 0);
        return Checker.get_2bit(self.active_2bit, n) == 3;
    }

    inline fn state_of(self: *const Product, n: u32) u32 {
        assert(n < self.node_count());
        if (self.live_view) return n;
        assert(n < self.n_state.items.len);
        return self.n_state.items[n];
    }

    inline fn part_of(self: *const Product, n: u32) u32 {
        assert(n < self.node_count());
        if (self.live_view) return self.loop_part;
        assert(n < self.n_part.items.len);
        return self.n_part.items[n];
    }

    inline fn adj_begin(self: *const Product, n: u32) u32 {
        assert(n <= self.node_count());
        if (self.live_view) return self.live.?.edge_start[n];
        assert(n < self.adj_start.items.len);
        return self.adj_start.items[n];
    }

    inline fn adj_to_of(self: *const Product, j: u32) u32 {
        assert(j < self.edge_count());
        assert(!self.live_view or self.live != null);
        if (self.live_view) return self.live.?.edge_to[j];
        return self.adj_to.items[j];
    }

    inline fn adj_edge_of(self: *const Product, j: u32) u32 {
        assert(j < self.edge_count());
        assert(!self.live_view or self.live != null);
        if (self.live_view) return j;
        return self.adj_edge.items[j];
    }

    inline fn inits(self: *const Product) []const u32 {
        assert(self.has_inits);
        assert(!self.live_view or self.live != null);
        if (self.live_view) return self.init_ref;
        assert(self.init_nodes.items.len > 0);
        return self.init_nodes.items;
    }
};

const LiveViewParts = struct {
    init_part: u32,
    loop_part: u32,
};

fn live_view_parts(tab: *const Tableau) ?LiveViewParts {
    assert(tab.form_ids.items.len > 0);
    assert(tab.particles.items.len <= particles_max + 1);
    if (tab.init.items.len != 1) return null;
    const p0 = tab.init.items[0];
    const pc = tab.particle_count();
    if (pc == 1) {
        const succ = tab.succ_of(p0);
        if (succ.len == 1 and succ[0] == p0) return .{ .init_part = p0, .loop_part = p0 };
        return null;
    }
    if (pc == 2) {
        const p1: u32 = 1 - p0;
        const s0 = tab.succ_of(p0);
        const s1 = tab.succ_of(p1);
        if (s0.len == 1 and s0[0] == p1 and s1.len == 1 and s1[0] == p1) {
            return .{ .init_part = p0, .loop_part = p1 };
        }
    }
    return null;
}

fn state_sat_particle(chk: *Checker, tab: *const Tableau, s: u32, p: u32) Error!bool {
    assert(s < chk.live.state_count);
    assert(p < tab.particle_count());
    for (tab.preds_of(p)) |pred| {
        if (!try chk.eval_pred(pred, s, null)) return false;
    }
    return true;
}

fn seed_live_view(
    chk: *Checker,
    tab: *const Tableau,
    parts: LiveViewParts,
    mark: []u8,
    queue: *std.ArrayList(u32),
) Error!void {
    assert(mark.len == Checker.packed_bytes(chk.live.state_count));
    assert(queue.items.len == 0);
    if (parts.init_part == parts.loop_part) {
        for (chk.csr.init_indices) |s| {
            if (Checker.get_2bit(mark, s) != 0) continue;
            const ok = try state_sat_particle(chk, tab, s, parts.loop_part);
            Checker.set_2bit(mark, s, if (ok) 2 else 1);
            if (ok) try queue.append(chk.gpa, s);
        }
        return;
    }
    for (chk.csr.init_indices) |s0| {
        if (!try state_sat_particle(chk, tab, s0, parts.init_part)) continue;
        var e: u32 = chk.live.edge_start[s0];
        while (e < chk.live.edge_start[s0 + 1]) : (e += 1) {
            const t = chk.live.edge_to[e];
            if (Checker.get_2bit(mark, t) != 0) continue;
            const ok = try state_sat_particle(chk, tab, t, parts.loop_part);
            Checker.set_2bit(mark, t, if (ok) 3 else 1);
            if (ok) try queue.append(chk.gpa, t);
        }
    }
}

fn build_live_view_product(chk: *Checker, tab: *const Tableau, parts: LiveViewParts) Error!Product {
    const n = chk.live.state_count;
    assert(n < invalid_id);
    assert(parts.init_part < tab.particle_count() and parts.loop_part < tab.particle_count());
    const mark = try chk.gpa.alloc(u8, Checker.packed_bytes(n));
    errdefer chk.gpa.free(mark);
    @memset(mark, 0);
    var queue: std.ArrayList(u32) = .empty;
    defer queue.deinit(chk.gpa);
    try seed_live_view(chk, tab, parts, mark, &queue);
    const has_inits = queue.items.len > 0;
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const s = queue.items[head];
        var e: u32 = chk.live.edge_start[s];
        while (e < chk.live.edge_start[s + 1]) : (e += 1) {
            const t = chk.live.edge_to[e];
            if (Checker.get_2bit(mark, t) != 0) continue;
            const ok = try state_sat_particle(chk, tab, t, parts.loop_part);
            Checker.set_2bit(mark, t, if (ok) 2 else 1);
            if (ok) try queue.append(chk.gpa, t);
        }
    }
    return .{
        .p_count = tab.particle_count(),
        .live_view = true,
        .has_inits = has_inits,
        .init_part = parts.init_part,
        .loop_part = parts.loop_part,
        .live = chk.live,
        .init_ref = chk.csr.init_indices,
        .active_2bit = mark,
    };
}

const dense_particles_max: u32 = 8;

/// Temporary lookup tables used while building `Product`; freed immediately once built.
const ProductIndex = struct {
    p_count: u32,
    dense: bool,
    trivial: bool,
    node_of: []u32 = &.{},
    cons_bits: []u8 = &.{},
    node_map: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    cons_map: std.AutoHashMapUnmanaged(u64, bool) = .empty,

    fn init(
        gpa: std.mem.Allocator,
        state_count: u32,
        tab: *const Tableau,
    ) Error!ProductIndex {
        const p_count = tab.particle_count();
        assert(p_count > 0);
        assert(state_count < invalid_id);
        const trivial = p_count == 1 and tab.preds_of(0).len == 0;
        const cells: u64 = @as(u64, state_count) * p_count;
        const dense = p_count <= dense_particles_max and cells < product_max;
        if (!dense) return .{ .p_count = p_count, .dense = false, .trivial = false };
        const node_of = try gpa.alloc(u32, @intCast(cells));
        errdefer gpa.free(node_of);
        @memset(node_of, invalid_id);
        const cons_bits: []u8 = if (trivial) &.{} else blk: {
            const cb = try gpa.alloc(u8, Checker.packed_bytes(@intCast(cells)));
            @memset(cb, 0);
            break :blk cb;
        };
        return .{
            .p_count = p_count,
            .dense = true,
            .trivial = trivial,
            .node_of = node_of,
            .cons_bits = cons_bits,
        };
    }

    fn deinit(self: *ProductIndex, gpa: std.mem.Allocator) void {
        assert(self.p_count > 0);
        assert(!self.trivial or self.cons_bits.len == 0);
        if (self.node_of.len > 0) gpa.free(self.node_of);
        if (self.cons_bits.len > 0) gpa.free(self.cons_bits);
        self.node_map.deinit(gpa);
        self.cons_map.deinit(gpa);
    }

    fn key(s: u32, p: u32) u64 {
        assert(s < invalid_id and p < invalid_id);
        assert(p <= particles_max);
        return (@as(u64, s) << 32) | p;
    }

    fn node(self: *ProductIndex, gpa: std.mem.Allocator, prod: *Product, s: u32, p: u32) Error!u32 {
        assert(p < self.p_count);
        assert(s < invalid_id);
        assert(prod.n_state.items.len == prod.n_part.items.len);
        if (self.dense) {
            const cell = @as(usize, s) * self.p_count + p;
            assert(cell < self.node_of.len);
            if (self.node_of[cell] != invalid_id) return self.node_of[cell];
            if (prod.n_state.items.len >= product_max) return error.ProductTooLarge;
            const id: u32 = @intCast(prod.n_state.items.len);
            self.node_of[cell] = id;
            try prod.n_state.append(gpa, s);
            try prod.n_part.append(gpa, p);
            return id;
        }
        const k = key(s, p);
        if (self.node_map.get(k)) |existing| return existing;
        if (prod.n_state.items.len >= product_max) return error.ProductTooLarge;
        const id: u32 = @intCast(prod.n_state.items.len);
        try self.node_map.put(gpa, k, id);
        try prod.n_state.append(gpa, s);
        try prod.n_part.append(gpa, p);
        return id;
    }

    fn cons(
        self: *ProductIndex,
        chk: *Checker,
        tab: *const Tableau,
        s: u32,
        p: u32,
    ) Error!bool {
        assert(p < self.p_count);
        assert(s < chk.live.state_count);
        assert(tab.particle_count() == self.p_count);
        if (self.trivial) return true;
        const preds = tab.preds_of(p);
        if (preds.len == 0) return true;
        if (self.dense) {
            const cell: u32 = @intCast(@as(usize, s) * self.p_count + p);
            const hit = Checker.get_2bit(self.cons_bits, cell);
            if (hit != 0) return hit == 2;
            const ok = try state_sat_particle(chk, tab, s, p);
            Checker.set_2bit(self.cons_bits, cell, if (ok) 2 else 1);
            return ok;
        }
        const k = key(s, p);
        if (self.cons_map.get(k)) |ok| return ok;
        const ok = try state_sat_particle(chk, tab, s, p);
        try self.cons_map.put(chk.gpa, k, ok);
        return ok;
    }
};

fn build_product(chk: *Checker, tab: *const Tableau) Error!Product {
    const p_count = tab.particle_count();
    assert(p_count > 0);
    assert(chk.live.state_count == chk.csr.state_count);
    if (live_view_parts(tab)) |parts| return build_live_view_product(chk, tab, parts);
    var pidx = try ProductIndex.init(chk.gpa, chk.live.state_count, tab);
    defer pidx.deinit(chk.gpa);
    var prod: Product = .{ .p_count = p_count };
    errdefer prod.deinit(chk.gpa);
    if (pidx.trivial) {
        try prod.n_state.ensureTotalCapacity(chk.gpa, chk.live.state_count);
        try prod.n_part.ensureTotalCapacity(chk.gpa, chk.live.state_count);
        try prod.adj_start.ensureTotalCapacity(chk.gpa, @as(usize, chk.live.state_count) + 1);
        try prod.adj_to.ensureTotalCapacity(chk.gpa, chk.live.edge_count());
        try prod.adj_edge.ensureTotalCapacity(chk.gpa, chk.live.edge_count());
    }
    for (chk.csr.init_indices) |s| {
        for (tab.init.items) |p| {
            if (!try pidx.cons(chk, tab, s, p)) continue;
            try prod.init_nodes.append(chk.gpa, try pidx.node(chk.gpa, &prod, s, p));
        }
    }
    var n: u32 = 0;
    while (n < prod.n_state.items.len) : (n += 1) {
        try prod.adj_start.append(chk.gpa, @intCast(prod.adj_to.items.len));
        const s = prod.n_state.items[n];
        const p = prod.n_part.items[n];
        const succs = tab.succ_of(p);
        var e: u32 = chk.live.edge_start[s];
        while (e < chk.live.edge_start[s + 1]) : (e += 1) {
            const t = chk.live.edge_to[e];
            for (succs) |q| {
                if (!try pidx.cons(chk, tab, t, q)) continue;
                const id = try pidx.node(chk.gpa, &prod, t, q);
                try prod.adj_to.append(chk.gpa, id);
                try prod.adj_edge.append(chk.gpa, e);
            }
        }
    }
    try prod.adj_start.append(chk.gpa, @intCast(prod.adj_to.items.len));
    prod.has_inits = prod.init_nodes.items.len > 0;
    shrink_product(chk.gpa, &prod);
    assert(prod.adj_start.items.len == prod.n_state.items.len + 1);
    return prod;
}

fn shrink_product(gpa: std.mem.Allocator, prod: *Product) void {
    assert(!prod.live_view);
    assert(prod.adj_to.items.len == prod.adj_edge.items.len);
    prod.n_state.shrinkAndFree(gpa, prod.n_state.items.len);
    prod.n_part.shrinkAndFree(gpa, prod.n_part.items.len);
    prod.adj_start.shrinkAndFree(gpa, prod.adj_start.items.len);
    prod.adj_to.shrinkAndFree(gpa, prod.adj_to.items.len);
    prod.adj_edge.shrinkAndFree(gpa, prod.adj_edge.items.len);
    prod.init_nodes.shrinkAndFree(gpa, prod.init_nodes.items.len);
}
fn check_group_inner(chk: *Checker, norm: *const Normalized, group: u32) Error!?Counterexample {
    assert(group < norm.groups.items.len);
    const tab = &norm.groups.items[group].tableau;
    assert(tab.form_ids.items.len > 0);
    var prod = try build_product(chk, tab);
    defer prod.deinit(chk.gpa);
    if (!prod.has_inits) return null;
    var class: std.ArrayList(u32) = .empty;
    defer class.deinit(chk.gpa);
    var search = try Search.init(chk, norm, tab, &prod);
    defer search.deinit();
    for (norm.pems.items, 0..) |leader, li| {
        if (leader.group != group) continue;
        const ea = norm.range_lits(leader.ea);
        if (ea_seen_before(norm, group, @intCast(li))) continue;
        class.clearRetainingCapacity();
        for (norm.pems.items[li..], li..) |pem, pi| {
            if (pem.group != group) continue;
            if (!std.mem.eql(TempId, norm.range_lits(pem.ea), ea)) continue;
            try class.append(chk.gpa, @intCast(pi));
        }
        try search.reset(ea, class.items);
        if (try search.run()) |cx| return cx;
    }
    return null;
}

fn ea_seen_before(norm: *const Normalized, group: u32, index: u32) bool {
    assert(index < norm.pems.items.len);
    assert(norm.pems.items[index].group == group);
    const ea = norm.range_lits(norm.pems.items[index].ea);
    for (norm.pems.items[0..index]) |pem| {
        if (pem.group != group) continue;
        if (std.mem.eql(TempId, norm.range_lits(pem.ea), ea)) return true;
    }
    return false;
}

const Target = struct {
    node: u32,
    /// Adjacency index of the edge to take from `node`, or `invalid_id` for none.
    adj: u32,
};

const Goal = union(enum) {
    component: u32,
    node: u32,
};

const SubFrame = struct {
    nodes_start: u32,
    nodes_len: u32,
    ea_a_start: u32,
    ea_a_len: u32,
};

/// Auxiliary sparse-reset Tarjan workspace for Streett (`SF`) SCC pruning. Allocated lazily
/// only when a PEM contains at least one Streett pair.
const SubTarjan = struct {
    index: []u32 = &.{},
    low: []u32 = &.{},
    comp: []u32 = &.{},
    on_stack: []bool = &.{},
    member_gen: []u32 = &.{},
    gen: u32 = 0,
    next_index: u32 = 0,
    comp_count: u32 = 0,
    stack: std.ArrayList(u32) = .empty,
    call_n: std.ArrayList(u32) = .empty,
    call_j: std.ArrayList(u32) = .empty,
    work_nodes: std.ArrayList(u32) = .empty,
    work_ea_a: std.ArrayList(TempId) = .empty,
    cur_ea_a: std.ArrayList(TempId) = .empty,
    frames: std.ArrayList(SubFrame) = .empty,
    scc_nodes: std.ArrayList(u32) = .empty,
    scc_ranges: std.ArrayList(Range) = .empty,
    scc_cids: std.ArrayList(u32) = .empty,
    viol_s: std.ArrayList(TempId) = .empty,
    viol_a: std.ArrayList(TempId) = .empty,

    fn ensure_init(self: *SubTarjan, gpa: std.mem.Allocator, n: u32) Error!void {
        assert(n < invalid_id);
        if (self.index.len == n) return;
        assert(self.index.len == 0);
        const index = try gpa.alloc(u32, n);
        errdefer gpa.free(index);
        const low = try gpa.alloc(u32, n);
        errdefer gpa.free(low);
        const comp = try gpa.alloc(u32, n);
        errdefer gpa.free(comp);
        const on_stack = try gpa.alloc(bool, n);
        errdefer gpa.free(on_stack);
        const member_gen = try gpa.alloc(u32, n);
        @memset(comp, invalid_id);
        @memset(member_gen, 0);
        self.index = index;
        self.low = low;
        self.comp = comp;
        self.on_stack = on_stack;
        self.member_gen = member_gen;
    }

    fn deinit(self: *SubTarjan, gpa: std.mem.Allocator) void {
        assert(self.index.len == self.low.len);
        assert(self.index.len == self.comp.len);
        if (self.index.len > 0) {
            gpa.free(self.index);
            gpa.free(self.low);
            gpa.free(self.comp);
            gpa.free(self.on_stack);
            gpa.free(self.member_gen);
        }
        self.stack.deinit(gpa);
        self.call_n.deinit(gpa);
        self.call_j.deinit(gpa);
        self.work_nodes.deinit(gpa);
        self.work_ea_a.deinit(gpa);
        self.cur_ea_a.deinit(gpa);
        self.frames.deinit(gpa);
        self.scc_nodes.deinit(gpa);
        self.scc_ranges.deinit(gpa);
        self.scc_cids.deinit(gpa);
        self.viol_s.deinit(gpa);
        self.viol_a.deinit(gpa);
    }
};

inline fn mask_words_len(count: usize) usize {
    assert(count <= invalid_id);
    const words = (count + 63) >> 6;
    assert(words * 64 >= count);
    return words;
}

inline fn mask_set(words: []u64, idx: usize) void {
    const wi = idx >> 6;
    assert(wi < words.len);
    assert((idx & 63) < 64);
    words[wi] |= @as(u64, 1) << @intCast(idx & 63);
}

inline fn mask_clear(words: []u64, idx: usize) void {
    const wi = idx >> 6;
    assert(wi < words.len);
    assert((idx & 63) < 64);
    words[wi] &= ~(@as(u64, 1) << @intCast(idx & 63));
}

inline fn mask_test(words: []const u64, idx: usize) bool {
    const wi = idx >> 6;
    assert(wi < words.len);
    assert((idx & 63) < 64);
    return (words[wi] & (@as(u64, 1) << @intCast(idx & 63))) != 0;
}

fn fill_mask_bits(words: []u64, count: usize) void {
    assert(words.len == mask_words_len(count));
    assert(count <= invalid_id);
    if (words.len == 0) return;
    @memset(words, std.math.maxInt(u64));
    const rem: u6 = @intCast(count & 63);
    if (rem != 0) words[words.len - 1] = (@as(u64, 1) << rem) - 1;
}

/// Reusable witness-mask buffers for single-pass SCC promise, AE, and Streett verification.
const SccMasks = struct {
    prom_rem: std.ArrayList(u64) = .empty,
    prom_wit: std.ArrayList(u32) = .empty,
    class_ae_s: std.ArrayList(TempId) = .empty,
    class_ae_a: std.ArrayList(TempId) = .empty,
    pem_ae_s_idx: std.ArrayList(u32) = .empty,
    pem_ae_s_range: std.ArrayList(Range) = .empty,
    pem_ae_a_idx: std.ArrayList(u32) = .empty,
    pem_ae_a_range: std.ArrayList(Range) = .empty,
    done_s: std.ArrayList(u64) = .empty,
    sat_s: std.ArrayList(u64) = .empty,
    todo_s: std.ArrayList(u64) = .empty,
    wit_s: std.ArrayList(u32) = .empty,
    done_a: std.ArrayList(u64) = .empty,
    sat_a: std.ArrayList(u64) = .empty,
    todo_a: std.ArrayList(u64) = .empty,
    wit_a: std.ArrayList(Target) = .empty,
    sp_ea_s: std.ArrayList(u64) = .empty,
    sp_ae_s: std.ArrayList(u64) = .empty,
    sp_ea_a: std.ArrayList(u64) = .empty,
    sp_ae_a: std.ArrayList(u64) = .empty,
    sp_has_wit: std.ArrayList(u64) = .empty,
    sp_wit: std.ArrayList(Target) = .empty,

    fn deinit(self: *SccMasks, gpa: std.mem.Allocator) void {
        assert(self.pem_ae_s_range.items.len == self.pem_ae_a_range.items.len);
        assert(self.done_s.items.len == self.sat_s.items.len);
        self.prom_rem.deinit(gpa);
        self.prom_wit.deinit(gpa);
        self.class_ae_s.deinit(gpa);
        self.class_ae_a.deinit(gpa);
        self.pem_ae_s_idx.deinit(gpa);
        self.pem_ae_s_range.deinit(gpa);
        self.pem_ae_a_idx.deinit(gpa);
        self.pem_ae_a_range.deinit(gpa);
        self.done_s.deinit(gpa);
        self.sat_s.deinit(gpa);
        self.todo_s.deinit(gpa);
        self.wit_s.deinit(gpa);
        self.done_a.deinit(gpa);
        self.sat_a.deinit(gpa);
        self.todo_a.deinit(gpa);
        self.wit_a.deinit(gpa);
        self.sp_ea_s.deinit(gpa);
        self.sp_ae_s.deinit(gpa);
        self.sp_ea_a.deinit(gpa);
        self.sp_ae_a.deinit(gpa);
        self.sp_has_wit.deinit(gpa);
        self.sp_wit.deinit(gpa);
    }

    fn intern_lit(gpa: std.mem.Allocator, list: *std.ArrayList(TempId), id: TempId) Error!u32 {
        assert(id < invalid_id);
        assert(list.items.len < invalid_id);
        for (list.items, 0..) |cur, i| {
            if (cur == id) return @intCast(i);
        }
        const idx: u32 = @intCast(list.items.len);
        try list.append(gpa, id);
        return idx;
    }

    fn build_class_tables(
        self: *SccMasks,
        gpa: std.mem.Allocator,
        norm: *const Normalized,
        class: []const u32,
    ) Error!void {
        assert(class.len > 0);
        assert(class.len <= norm.pems.items.len);
        self.class_ae_s.clearRetainingCapacity();
        self.class_ae_a.clearRetainingCapacity();
        self.pem_ae_s_idx.clearRetainingCapacity();
        self.pem_ae_s_range.clearRetainingCapacity();
        self.pem_ae_a_idx.clearRetainingCapacity();
        self.pem_ae_a_range.clearRetainingCapacity();
        for (class) |pi| {
            const pem = norm.pems.items[pi];
            const s_start: u32 = @intCast(self.pem_ae_s_idx.items.len);
            for (norm.range_lits(pem.ae_state)) |x| {
                const u = try intern_lit(gpa, &self.class_ae_s, x);
                try self.pem_ae_s_idx.append(gpa, u);
            }
            try self.pem_ae_s_range.append(gpa, .{
                .start = s_start,
                .len = @intCast(self.pem_ae_s_idx.items.len - s_start),
            });
            const a_start: u32 = @intCast(self.pem_ae_a_idx.items.len);
            for (norm.range_lits(pem.ae_action)) |x| {
                const u = try intern_lit(gpa, &self.class_ae_a, x);
                try self.pem_ae_a_idx.append(gpa, u);
            }
            try self.pem_ae_a_range.append(gpa, .{
                .start = a_start,
                .len = @intCast(self.pem_ae_a_idx.items.len - a_start),
            });
        }
        const sw = mask_words_len(self.class_ae_s.items.len);
        try self.done_s.resize(gpa, sw);
        try self.sat_s.resize(gpa, sw);
        try self.todo_s.resize(gpa, sw);
        try self.wit_s.resize(gpa, self.class_ae_s.items.len);
        const aw = mask_words_len(self.class_ae_a.items.len);
        try self.done_a.resize(gpa, aw);
        try self.sat_a.resize(gpa, aw);
        try self.todo_a.resize(gpa, aw);
        try self.wit_a.resize(gpa, self.class_ae_a.items.len);
    }

    fn reset_scc(self: *SccMasks) void {
        assert(self.done_s.items.len == self.sat_s.items.len);
        assert(self.done_a.items.len == self.sat_a.items.len);
        @memset(self.done_s.items, 0);
        @memset(self.sat_s.items, 0);
        @memset(self.done_a.items, 0);
        @memset(self.sat_a.items, 0);
    }

    fn ensure_streett(self: *SccMasks, gpa: std.mem.Allocator, count: usize) Error!void {
        assert(count > 0);
        assert(count < invalid_id);
        const w = mask_words_len(count);
        try self.sp_ea_s.resize(gpa, w);
        try self.sp_ae_s.resize(gpa, w);
        try self.sp_ea_a.resize(gpa, w);
        try self.sp_ae_a.resize(gpa, w);
        try self.sp_has_wit.resize(gpa, w);
        try self.sp_wit.resize(gpa, count);
        @memset(self.sp_ea_s.items, 0);
        @memset(self.sp_ae_s.items, 0);
        @memset(self.sp_ea_a.items, 0);
        @memset(self.sp_ae_a.items, 0);
        @memset(self.sp_has_wit.items, 0);
    }
};

/// Iterative Tarjan SCC over the product graph restricted to edges satisfying the `ea` class,
/// fair-component filtering, and lasso reconstruction.
const Search = struct {
    chk: *Checker,
    norm: *const Normalized,
    tab: *const Tableau,
    prod: *const Product,
    ea: []const TempId = &.{},
    class: []const u32 = &.{},
    ea_state: std.ArrayList(TempId) = .empty,
    ea_action: std.ArrayList(TempId) = .empty,
    node_ok_cache: []u8 = &.{},
    ok_cache: []u8 = &.{},
    index: []u32,
    low: []u32,
    comp: []u32,
    active_comp: []const u32,
    active_ea_a: []const TempId = &.{},
    sub: SubTarjan = .{},
    masks: SccMasks = .{},
    on_stack: []bool,
    prev: []i64 = &.{},
    prev_e: []u32 = &.{},
    next_index: u32 = 0,
    comp_count: u32 = 0,
    stack: std.ArrayList(u32) = .empty,
    call_n: std.ArrayList(u32) = .empty,
    call_j: std.ArrayList(u32) = .empty,
    queue: std.ArrayList(u32) = .empty,
    targets: std.ArrayList(Target) = .empty,
    path_nodes: std.ArrayList(u32) = .empty,
    path_edges: std.ArrayList(u32) = .empty,
    pre_nodes: std.ArrayList(u32) = .empty,
    pre_edges: std.ArrayList(u32) = .empty,
    cyc_nodes: std.ArrayList(u32) = .empty,
    cyc_edges: std.ArrayList(u32) = .empty,

    fn init(
        chk: *Checker,
        norm: *const Normalized,
        tab: *const Tableau,
        prod: *const Product,
    ) Error!Search {
        assert(prod.has_inits);
        assert(tab.form_ids.items.len > 0);
        const gpa = chk.gpa;
        const n = prod.node_count();
        const index = try gpa.alloc(u32, n);
        errdefer gpa.free(index);
        const low = try gpa.alloc(u32, n);
        errdefer gpa.free(low);
        const comp = try gpa.alloc(u32, n);
        errdefer gpa.free(comp);
        const on_stack = try gpa.alloc(bool, n);
        return .{
            .chk = chk,
            .norm = norm,
            .tab = tab,
            .prod = prod,
            .index = index,
            .low = low,
            .comp = comp,
            .active_comp = comp,
            .on_stack = on_stack,
        };
    }

    fn reset(self: *Search, ea: []const TempId, class: []const u32) Error!void {
        assert(class.len > 0);
        assert(self.index.len == self.prod.node_count());
        const gpa = self.chk.gpa;
        self.ea = ea;
        self.class = class;
        self.active_comp = self.comp;
        self.active_ea_a = &.{};
        self.ea_state.clearRetainingCapacity();
        self.ea_action.clearRetainingCapacity();
        for (ea) |x| {
            if (self.chk.pool.level(x) <= level_state) {
                try self.ea_state.append(gpa, x);
            } else {
                try self.ea_action.append(gpa, x);
            }
        }
        if (self.ea_state.items.len > 0) {
            if (self.node_ok_cache.len == 0) {
                const nc = self.prod.node_count();
                self.node_ok_cache = try gpa.alloc(u8, Checker.packed_bytes(nc));
            }
            @memset(self.node_ok_cache, 0);
        }
        if (self.ea_action.items.len > 0) {
            if (self.ok_cache.len == 0) {
                const ec: u32 = @intCast(self.prod.edge_count());
                self.ok_cache = try gpa.alloc(u8, Checker.packed_bytes(ec));
            }
            @memset(self.ok_cache, 0);
        }
        @memset(self.index, invalid_id);
        @memset(self.comp, invalid_id);
        @memset(self.on_stack, false);
        self.next_index = 0;
        self.comp_count = 0;
        self.stack.clearRetainingCapacity();
        self.call_n.clearRetainingCapacity();
        self.call_j.clearRetainingCapacity();
        self.targets.clearRetainingCapacity();
        try self.masks.build_class_tables(gpa, self.norm, class);
    }

    fn deinit(self: *Search) void {
        const gpa = self.chk.gpa;
        assert(self.index.len == self.low.len);
        assert(self.prev.len == self.prev_e.len);
        if (self.node_ok_cache.len > 0) gpa.free(self.node_ok_cache);
        if (self.ok_cache.len > 0) gpa.free(self.ok_cache);
        gpa.free(self.index);
        gpa.free(self.low);
        gpa.free(self.comp);
        gpa.free(self.on_stack);
        if (self.prev.len > 0) gpa.free(self.prev);
        if (self.prev_e.len > 0) gpa.free(self.prev_e);
        self.ea_state.deinit(gpa);
        self.ea_action.deinit(gpa);
        self.sub.deinit(gpa);
        self.masks.deinit(gpa);
        self.stack.deinit(gpa);
        self.call_n.deinit(gpa);
        self.call_j.deinit(gpa);
        self.queue.deinit(gpa);
        self.targets.deinit(gpa);
        self.path_nodes.deinit(gpa);
        self.path_edges.deinit(gpa);
        self.pre_nodes.deinit(gpa);
        self.pre_edges.deinit(gpa);
        self.cyc_nodes.deinit(gpa);
        self.cyc_edges.deinit(gpa);
    }

    /// Whether product node `n` satisfies every state-level `<>[]` constraint (cached).
    fn node_ea_ok(self: *Search, n: u32) Error!bool {
        assert(n < self.prod.node_count());
        assert(self.index.len == self.prod.node_count());
        if (self.ea_state.items.len == 0) return true;
        const cached = Checker.get_2bit(self.node_ok_cache, n);
        if (cached != 0) return cached == 2;
        var ok = true;
        const s = self.prod.state_of(n);
        for (self.ea_state.items) |x| {
            if (!try self.chk.eval_pred(x, s, null)) {
                ok = false;
                break;
            }
        }
        Checker.set_2bit(self.node_ok_cache, n, if (ok) 2 else 1);
        return ok;
    }

    /// Whether product edge `j` (leaving node `n`) satisfies every `<>[]` constraint (cached).
    fn edge_ok(self: *Search, n: u32, j: u32) Error!bool {
        assert(j >= self.prod.adj_begin(n));
        assert(j < self.prod.adj_begin(n + 1));
        if (!try self.node_ea_ok(n)) return false;
        if (self.ea_action.items.len == 0) return true;
        const cached = Checker.get_2bit(self.ok_cache, j);
        if (cached != 0) return cached == 2;
        var ok = true;
        const s = self.prod.state_of(n);
        const e = self.prod.adj_edge_of(j);
        for (self.ea_action.items) |x| {
            if (!try self.chk.eval_pred(x, s, e)) {
                ok = false;
                break;
            }
        }
        Checker.set_2bit(self.ok_cache, j, if (ok) 2 else 1);
        return ok;
    }

    fn internal(self: *Search, n: u32, j: u32, cid: u32) Error!bool {
        assert(self.active_comp.len == self.index.len);
        assert(j < self.prod.edge_count());
        if (self.active_comp[self.prod.adj_to_of(j)] != cid) return false;
        if (!try self.edge_ok(n, j)) return false;
        if (self.active_ea_a.len > 0) {
            const s = self.prod.state_of(n);
            const e = self.prod.adj_edge_of(j);
            for (self.active_ea_a) |x| {
                if (!try self.chk.eval_pred(x, s, e)) return false;
            }
        }
        return true;
    }

    fn run(self: *Search) Error!?Counterexample {
        const n = self.prod.node_count();
        assert(self.index.len == n);
        assert(self.stack.items.len == 0);
        var root: u32 = 0;
        while (root < n) : (root += 1) {
            if (!self.prod.is_active(root)) continue;
            if (self.index[root] != invalid_id) continue;
            if (!try self.node_ea_ok(root)) {
                self.index[root] = self.next_index;
                self.next_index += 1;
                continue;
            }
            if (try self.visit(root)) |cx| return cx;
        }
        return null;
    }

    fn open(self: *Search, n: u32) Error!void {
        assert(self.index[n] == invalid_id);
        assert(!self.on_stack[n] and self.prod.is_active(n));
        self.index[n] = self.next_index;
        self.low[n] = self.next_index;
        self.next_index += 1;
        try self.stack.append(self.chk.gpa, n);
        self.on_stack[n] = true;
        try self.call_n.append(self.chk.gpa, n);
        try self.call_j.append(self.chk.gpa, self.prod.adj_begin(n));
    }

    fn visit(self: *Search, root: u32) Error!?Counterexample {
        assert(self.call_n.items.len == 0);
        try self.open(root);
        const max_steps: u64 = @as(u64, self.prod.node_count()) * 2 + 1;
        var steps: u64 = 0;
        while (self.call_n.items.len > 0) : (steps += 1) {
            if (steps >= max_steps) return error.StepLimitExceeded;
            const n = self.call_n.items[self.call_n.items.len - 1];
            if (try self.advance(n)) |w| {
                try self.open(w);
                continue;
            }
            _ = self.call_n.pop();
            _ = self.call_j.pop();
            if (self.call_n.items.len > 0) {
                const parent = self.call_n.items[self.call_n.items.len - 1];
                self.low[parent] = @min(self.low[parent], self.low[n]);
            }
            if (self.low[n] == self.index[n]) {
                if (try self.close_component(n)) |cx| return cx;
            }
        }
        assert(self.call_j.items.len == 0);
        return null;
    }

    /// Scans the remaining edges of the top frame; returns an unvisited successor to descend into.
    fn advance(self: *Search, n: u32) Error!?u32 {
        const frame = self.call_j.items.len - 1;
        assert(self.call_n.items[frame] == n);
        const end = self.prod.adj_begin(n + 1);
        var j = self.call_j.items[frame];
        assert(j <= end);
        const has_ea = self.ea_state.items.len > 0 or self.ea_action.items.len > 0;
        if (!has_ea) {
            const adj_to = if (self.prod.live_view)
                self.prod.live.?.edge_to
            else
                self.prod.adj_to.items;
            while (j < end) : (j += 1) {
                const w = adj_to[j];
                if (!self.prod.is_active(w)) continue;
                if (self.index[w] == invalid_id) {
                    self.call_j.items[frame] = j + 1;
                    return w;
                }
                if (self.on_stack[w]) self.low[n] = @min(self.low[n], self.index[w]);
            }
            self.call_j.items[frame] = end;
            return null;
        }
        while (j < end) : (j += 1) {
            const w = self.prod.adj_to_of(j);
            if (!self.prod.is_active(w)) continue;
            if (!try self.edge_ok(n, j)) continue;
            if (!try self.node_ea_ok(w)) continue;
            if (self.index[w] == invalid_id) {
                self.call_j.items[frame] = j + 1;
                return w;
            }
            if (self.on_stack[w]) self.low[n] = @min(self.low[n], self.index[w]);
        }
        self.call_j.items[frame] = end;
        return null;
    }

    fn close_component(self: *Search, n: u32) Error!?Counterexample {
        assert(self.on_stack[n]);
        var start: usize = self.stack.items.len;
        while (start > 0) {
            start -= 1;
            if (self.stack.items[start] == n) break;
        }
        assert(self.stack.items[start] == n);
        const cid = self.comp_count;
        for (self.stack.items[start..]) |w| {
            self.on_stack[w] = false;
            self.comp[w] = cid;
        }
        self.comp_count += 1;
        const cx = try self.check_component(self.stack.items[start..], cid);
        self.stack.shrinkRetainingCapacity(start);
        return cx;
    }

    fn fill_promises(self: *Search, members: []const u32) Error!bool {
        assert(members.len > 0);
        assert(self.tab.form_ids.items.len > 0);
        self.targets.clearRetainingCapacity();
        const promises = self.tab.promises.items;
        if (promises.len == 0) return true;
        if (self.prod.live_view) {
            const p = self.prod.loop_part;
            for (promises) |promise| {
                if (self.tab.has_form(p, promise[0]) and !self.tab.has_form(p, promise[1])) {
                    return false;
                }
                try self.targets.append(self.chk.gpa, .{ .node = members[0], .adj = invalid_id });
            }
            return true;
        }
        const gpa = self.chk.gpa;
        const n_words = mask_words_len(promises.len);
        try self.masks.prom_rem.resize(gpa, n_words);
        try self.masks.prom_wit.resize(gpa, promises.len);
        const rem = self.masks.prom_rem.items;
        fill_mask_bits(rem, promises.len);
        var left = promises.len;
        for (members) |m| {
            const p = self.prod.part_of(m);
            for (rem, 0..) |*word_ptr, wi| {
                var w = word_ptr.*;
                while (w != 0) {
                    const bit: usize = @ctz(w);
                    w &= w - 1;
                    const k = (wi << 6) + bit;
                    const pr = promises[k];
                    if (!self.tab.has_form(p, pr[0]) or self.tab.has_form(p, pr[1])) {
                        self.masks.prom_wit.items[k] = m;
                        mask_clear(rem, k);
                        left -= 1;
                    }
                }
            }
            if (left == 0) break;
        }
        if (left != 0) return false;
        for (self.masks.prom_wit.items) |m| {
            try self.targets.append(gpa, .{ .node = m, .adj = invalid_id });
        }
        return true;
    }

    fn check_component(self: *Search, members: []const u32, cid: u32) Error!?Counterexample {
        assert(members.len > 0);
        assert(self.comp[members[0]] == cid);
        if (members.len == 1 and try self.find_edge(members, cid, null) == null) return null;
        if (!try self.fill_promises(members)) return null;
        const base = self.targets.items.len;
        self.masks.reset_scc();
        for (self.class, 0..) |pi, ci| {
            const pem = self.norm.pems.items[pi];
            self.targets.shrinkRetainingCapacity(base);
            if (!try self.collect_class_pem_targets(members, cid, ci)) continue;
            if (pem.streett.len == 0) return try self.counterexample(cid);
            if (try self.check_streett_pairs(members, cid, pem)) {
                return try self.counterexample(cid);
            }
            if (try self.refine_streett(members, pem)) |cx| return cx;
            if (self.class.len > 1) _ = try self.fill_promises(members);
        }
        return null;
    }

    fn eval_class_ae_state(self: *Search, members: []const u32, ci: usize) Error!bool {
        assert(members.len > 0);
        assert(ci < self.masks.pem_ae_s_range.items.len);
        const r = self.masks.pem_ae_s_range.items[ci];
        if (r.len == 0) return true;
        const idxs = self.masks.pem_ae_s_idx.items[r.start..][0..r.len];
        const done = self.masks.done_s.items;
        const sat = self.masks.sat_s.items;
        const todo = self.masks.todo_s.items;
        @memset(todo, 0);
        var left: usize = 0;
        for (idxs) |u| {
            if (mask_test(done, u)) {
                if (!mask_test(sat, u)) return false;
            } else if (!mask_test(todo, u)) {
                mask_set(todo, u);
                left += 1;
            }
        }
        if (left == 0) return true;
        const lits = self.masks.class_ae_s.items;
        for (members) |m| {
            const s = self.prod.state_of(m);
            for (todo, 0..) |*word_ptr, wi| {
                var w = word_ptr.*;
                while (w != 0) {
                    const bit: usize = @ctz(w);
                    w &= w - 1;
                    const u = (wi << 6) + bit;
                    if (try self.chk.eval_pred(lits[u], s, null)) {
                        self.masks.wit_s.items[u] = m;
                        mask_set(sat, u);
                        mask_set(done, u);
                        mask_clear(todo, u);
                        left -= 1;
                    }
                }
            }
            if (left == 0) return true;
        }
        for (done, todo) |*d, t| d.* |= t;
        return false;
    }

    fn eval_class_ae_action(self: *Search, members: []const u32, cid: u32, ci: usize) Error!bool {
        assert(members.len > 0);
        assert(ci < self.masks.pem_ae_a_range.items.len);
        const r = self.masks.pem_ae_a_range.items[ci];
        if (r.len == 0) return true;
        const idxs = self.masks.pem_ae_a_idx.items[r.start..][0..r.len];
        const done = self.masks.done_a.items;
        const sat = self.masks.sat_a.items;
        const todo = self.masks.todo_a.items;
        @memset(todo, 0);
        var left: usize = 0;
        for (idxs) |u| {
            if (mask_test(done, u)) {
                if (!mask_test(sat, u)) return false;
            } else if (!mask_test(todo, u)) {
                mask_set(todo, u);
                left += 1;
            }
        }
        if (left == 0) return true;
        const lits = self.masks.class_ae_a.items;
        for (members) |m| {
            const s = self.prod.state_of(m);
            var j = self.prod.adj_begin(m);
            const end = self.prod.adj_begin(m + 1);
            while (j < end) : (j += 1) {
                if (!try self.internal(m, j, cid)) continue;
                const e = self.prod.adj_edge_of(j);
                for (todo, 0..) |*word_ptr, wi| {
                    var w = word_ptr.*;
                    while (w != 0) {
                        const bit: usize = @ctz(w);
                        w &= w - 1;
                        const u = (wi << 6) + bit;
                        if (try self.chk.eval_pred(lits[u], s, e)) {
                            self.masks.wit_a.items[u] = .{ .node = m, .adj = j };
                            mask_set(sat, u);
                            mask_set(done, u);
                            mask_clear(todo, u);
                            left -= 1;
                        }
                    }
                }
                if (left == 0) return true;
            }
        }
        for (done, todo) |*d, t| d.* |= t;
        return false;
    }

    fn collect_class_pem_targets(
        self: *Search,
        members: []const u32,
        cid: u32,
        ci: usize,
    ) Error!bool {
        assert(members.len > 0);
        assert(ci < self.class.len);
        if (!try self.eval_class_ae_state(members, ci)) return false;
        if (!try self.eval_class_ae_action(members, cid, ci)) return false;
        const gpa = self.chk.gpa;
        const sr = self.masks.pem_ae_s_range.items[ci];
        for (self.masks.pem_ae_s_idx.items[sr.start..][0..sr.len]) |u| {
            try self.targets.append(gpa, .{ .node = self.masks.wit_s.items[u], .adj = invalid_id });
        }
        const ar = self.masks.pem_ae_a_range.items[ci];
        for (self.masks.pem_ae_a_idx.items[ar.start..][0..ar.len]) |u| {
            try self.targets.append(gpa, self.masks.wit_a.items[u]);
        }
        return true;
    }

    fn streett_node_pass(
        self: *Search,
        members: []const u32,
        pairs: []const StreettPair,
        ea_s_left: *usize,
        ae_s_left: *usize,
    ) Error!void {
        assert(members.len > 0 and pairs.len > 0);
        assert(self.masks.sp_ea_s.items.len == mask_words_len(pairs.len));
        const ea_s = self.masks.sp_ea_s.items;
        const ae_s = self.masks.sp_ae_s.items;
        const has_wit = self.masks.sp_has_wit.items;
        for (members) |m| {
            if (ea_s_left.* == 0 and ae_s_left.* == 0) break;
            const s = self.prod.state_of(m);
            for (ea_s, 0..) |*word_ptr, wi| {
                var w = word_ptr.*;
                while (w != 0) {
                    const bit: usize = @ctz(w);
                    w &= w - 1;
                    const k = (wi << 6) + bit;
                    if (!try self.chk.eval_pred(pairs[k].ea_body, s, null)) {
                        mask_clear(ea_s, k);
                        ea_s_left.* -= 1;
                    }
                }
            }
            for (ae_s, 0..) |*word_ptr, wi| {
                var w = word_ptr.*;
                while (w != 0) {
                    const bit: usize = @ctz(w);
                    w &= w - 1;
                    const k = (wi << 6) + bit;
                    if (try self.chk.eval_pred(pairs[k].ae_body, s, null)) {
                        self.masks.sp_wit.items[k] = .{ .node = m, .adj = invalid_id };
                        mask_set(has_wit, k);
                        mask_clear(ae_s, k);
                        ae_s_left.* -= 1;
                    }
                }
            }
        }
    }

    fn streett_edge_pass(
        self: *Search,
        members: []const u32,
        cid: u32,
        pairs: []const StreettPair,
        ae_a_left: *usize,
        ea_a_left: *usize,
    ) Error!void {
        assert(members.len > 0 and pairs.len > 0);
        assert(self.masks.sp_ae_a.items.len == mask_words_len(pairs.len));
        const ae_a = self.masks.sp_ae_a.items;
        const ea_a = self.masks.sp_ea_a.items;
        const has_wit = self.masks.sp_has_wit.items;
        for (members) |m| {
            if (ae_a_left.* == 0 and ea_a_left.* == 0) break;
            const s = self.prod.state_of(m);
            var j = self.prod.adj_begin(m);
            const end = self.prod.adj_begin(m + 1);
            while (j < end) : (j += 1) {
                if (!try self.internal(m, j, cid)) continue;
                const e = self.prod.adj_edge_of(j);
                for (ae_a, 0..) |*word_ptr, wi| {
                    var w = word_ptr.*;
                    while (w != 0) {
                        const bit: usize = @ctz(w);
                        w &= w - 1;
                        const k = (wi << 6) + bit;
                        if (try self.chk.eval_pred(pairs[k].ae_body, s, e)) {
                            self.masks.sp_wit.items[k] = .{ .node = m, .adj = j };
                            mask_set(has_wit, k);
                            mask_clear(ae_a, k);
                            ae_a_left.* -= 1;
                            if (mask_test(ea_a, k)) {
                                mask_clear(ea_a, k);
                                ea_a_left.* -= 1;
                            }
                        }
                    }
                }
                for (ea_a, 0..) |*word_ptr, wi| {
                    var w = word_ptr.*;
                    while (w != 0) {
                        const bit: usize = @ctz(w);
                        w &= w - 1;
                        const k = (wi << 6) + bit;
                        if (!try self.chk.eval_pred(pairs[k].ea_body, s, e)) {
                            mask_clear(ea_a, k);
                            ea_a_left.* -= 1;
                        }
                    }
                }
                if (ae_a_left.* == 0 and ea_a_left.* == 0) break;
            }
        }
    }

    fn check_streett_pairs(self: *Search, members: []const u32, cid: u32, pem: Pem) Error!bool {
        assert(members.len > 0 and pem.streett.len > 0);
        assert(pem.group < self.norm.groups.items.len);
        const gpa = self.chk.gpa;
        const pairs = self.norm.range_streett(pem.streett);
        self.sub.viol_s.clearRetainingCapacity();
        self.sub.viol_a.clearRetainingCapacity();
        try self.masks.ensure_streett(gpa, pairs.len);
        var ea_s_left: usize = 0;
        var ae_s_left: usize = 0;
        for (pairs, 0..) |sp, k| {
            if (self.chk.pool.level(sp.ea_body) <= level_state) {
                mask_set(self.masks.sp_ea_s.items, k);
                ea_s_left += 1;
            }
            if (self.chk.pool.level(sp.ae_body) <= level_state) {
                mask_set(self.masks.sp_ae_s.items, k);
                ae_s_left += 1;
            }
        }
        if (ea_s_left > 0 or ae_s_left > 0) {
            try self.streett_node_pass(members, pairs, &ea_s_left, &ae_s_left);
        }
        var ae_a_left: usize = 0;
        var ea_a_left: usize = 0;
        for (pairs, 0..) |sp, k| {
            const ea_is_state = self.chk.pool.level(sp.ea_body) <= level_state;
            if (ea_is_state and mask_test(self.masks.sp_ea_s.items, k)) continue;
            if (mask_test(self.masks.sp_has_wit.items, k)) continue;
            if (self.chk.pool.level(sp.ae_body) > level_state) {
                mask_set(self.masks.sp_ae_a.items, k);
                ae_a_left += 1;
            }
            if (!ea_is_state) {
                mask_set(self.masks.sp_ea_a.items, k);
                ea_a_left += 1;
            }
        }
        if (ae_a_left > 0 or ea_a_left > 0) {
            try self.streett_edge_pass(members, cid, pairs, &ae_a_left, &ea_a_left);
        }
        for (pairs, 0..) |sp, k| {
            const ea_is_state = self.chk.pool.level(sp.ea_body) <= level_state;
            if (ea_is_state and mask_test(self.masks.sp_ea_s.items, k)) continue;
            if (mask_test(self.masks.sp_has_wit.items, k)) {
                try self.targets.append(gpa, self.masks.sp_wit.items[k]);
                continue;
            }
            if (!ea_is_state and mask_test(self.masks.sp_ea_a.items, k)) continue;
            if (ea_is_state) {
                try self.sub.viol_s.append(gpa, sp.ea_body);
            } else {
                try self.sub.viol_a.append(gpa, sp.ea_body);
            }
        }
        return self.sub.viol_s.items.len == 0 and self.sub.viol_a.items.len == 0;
    }

    fn push_streett_frame(
        self: *Search,
        members: []const u32,
        base_ea_a: []const TempId,
    ) Error!void {
        assert(members.len > 0);
        assert(self.sub.viol_s.items.len > 0 or self.sub.viol_a.items.len > 0);
        const gpa = self.chk.gpa;
        const n_start: u32 = @intCast(self.sub.work_nodes.items.len);
        for (members) |m| {
            var keep = true;
            for (self.sub.viol_s.items) |x| {
                if (!try self.chk.eval_pred(x, self.prod.state_of(m), null)) {
                    keep = false;
                    break;
                }
            }
            if (keep) try self.sub.work_nodes.append(gpa, m);
        }
        const n_len: u32 = @intCast(self.sub.work_nodes.items.len - n_start);
        if (n_len == 0) return;
        const ea_start: u32 = @intCast(self.sub.work_ea_a.items.len);
        try self.sub.work_ea_a.appendSlice(gpa, base_ea_a);
        try self.sub.work_ea_a.appendSlice(gpa, self.sub.viol_a.items);
        const ea_len: u32 = @intCast(self.sub.work_ea_a.items.len - ea_start);
        try self.sub.frames.append(gpa, .{
            .nodes_start = n_start,
            .nodes_len = n_len,
            .ea_a_start = ea_start,
            .ea_a_len = ea_len,
        });
    }

    fn refine_streett(self: *Search, outer_members: []const u32, pem: Pem) Error!?Counterexample {
        assert(outer_members.len > 0 and pem.streett.len > 0);
        assert(self.active_ea_a.len == 0);
        const gpa = self.chk.gpa;
        try self.sub.ensure_init(gpa, self.prod.node_count());
        self.sub.work_nodes.clearRetainingCapacity();
        self.sub.work_ea_a.clearRetainingCapacity();
        self.sub.frames.clearRetainingCapacity();
        try self.push_streett_frame(outer_members, &.{});
        defer {
            self.active_comp = self.comp;
            self.active_ea_a = &.{};
        }
        var rounds: u32 = 0;
        while (self.sub.frames.pop()) |fr| : (rounds += 1) {
            if (rounds >= steps_max) return error.StepLimitExceeded;
            self.sub.cur_ea_a.clearRetainingCapacity();
            try self.sub.cur_ea_a.appendSlice(
                gpa,
                self.sub.work_ea_a.items[fr.ea_a_start..][0..fr.ea_a_len],
            );
            self.active_comp = self.sub.comp;
            self.active_ea_a = self.sub.cur_ea_a.items;
            const nodes = self.sub.work_nodes.items[fr.nodes_start..][0..fr.nodes_len];
            try self.run_sub_tarjan(nodes);
            for (self.sub.scc_ranges.items, self.sub.scc_cids.items) |sr, scid| {
                const sm = self.sub.scc_nodes.items[sr.start..][0..sr.len];
                if (sm.len == 1 and try self.find_edge(sm, scid, null) == null) continue;
                if (!try self.fill_promises(sm)) continue;
                if (!try self.collect_pem_targets(sm, scid, pem)) continue;
                if (try self.check_streett_pairs(sm, scid, pem)) {
                    return try self.counterexample(scid);
                }
                try self.push_streett_frame(sm, self.sub.cur_ea_a.items);
            }
        }
        return null;
    }

    fn run_sub_tarjan(self: *Search, nodes: []const u32) Error!void {
        assert(nodes.len > 0);
        assert(self.sub.index.len == self.prod.node_count());
        const sub = &self.sub;
        if (sub.gen == std.math.maxInt(u32)) {
            @memset(sub.member_gen, 0);
            sub.gen = 0;
        }
        sub.gen += 1;
        const gen = sub.gen;
        for (nodes) |m| {
            sub.member_gen[m] = gen;
            sub.index[m] = invalid_id;
            sub.on_stack[m] = false;
        }
        sub.next_index = 0;
        sub.stack.clearRetainingCapacity();
        sub.call_n.clearRetainingCapacity();
        sub.call_j.clearRetainingCapacity();
        sub.scc_nodes.clearRetainingCapacity();
        sub.scc_ranges.clearRetainingCapacity();
        sub.scc_cids.clearRetainingCapacity();
        for (nodes) |root| {
            if (sub.index[root] != invalid_id) continue;
            try self.sub_visit(root, gen);
        }
    }

    fn sub_open(self: *Search, n: u32) Error!void {
        const sub = &self.sub;
        assert(sub.index[n] == invalid_id);
        assert(!sub.on_stack[n]);
        sub.index[n] = sub.next_index;
        sub.low[n] = sub.next_index;
        sub.next_index += 1;
        try sub.stack.append(self.chk.gpa, n);
        sub.on_stack[n] = true;
        try sub.call_n.append(self.chk.gpa, n);
        try sub.call_j.append(self.chk.gpa, self.prod.adj_begin(n));
    }

    fn sub_visit(self: *Search, root: u32, gen: u32) Error!void {
        const sub = &self.sub;
        assert(sub.call_n.items.len == 0);
        assert(sub.member_gen[root] == gen);
        try self.sub_open(root);
        const max_steps: u64 = @as(u64, self.prod.node_count()) * 2 + 1;
        var steps: u64 = 0;
        while (sub.call_n.items.len > 0) : (steps += 1) {
            if (steps >= max_steps) return error.StepLimitExceeded;
            const n = sub.call_n.items[sub.call_n.items.len - 1];
            if (try self.sub_advance(n, gen)) |w| {
                try self.sub_open(w);
                continue;
            }
            _ = sub.call_n.pop();
            _ = sub.call_j.pop();
            if (sub.call_n.items.len > 0) {
                const parent = sub.call_n.items[sub.call_n.items.len - 1];
                sub.low[parent] = @min(sub.low[parent], sub.low[n]);
            }
            if (sub.low[n] == sub.index[n]) try self.sub_close_comp(n);
        }
    }

    fn sub_advance(self: *Search, n: u32, gen: u32) Error!?u32 {
        const sub = &self.sub;
        const frame = sub.call_j.items.len - 1;
        assert(sub.call_n.items[frame] == n);
        const end = self.prod.adj_begin(n + 1);
        var j = sub.call_j.items[frame];
        assert(j <= end);
        while (j < end) : (j += 1) {
            const w = self.prod.adj_to_of(j);
            if (sub.member_gen[w] != gen) continue;
            if (!try self.edge_ok(n, j)) continue;
            if (self.active_ea_a.len > 0) {
                const s = self.prod.state_of(n);
                const e = self.prod.adj_edge_of(j);
                var ok = true;
                for (self.active_ea_a) |x| {
                    if (!try self.chk.eval_pred(x, s, e)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;
            }
            if (sub.index[w] == invalid_id) {
                sub.call_j.items[frame] = j + 1;
                return w;
            }
            if (sub.on_stack[w]) sub.low[n] = @min(sub.low[n], sub.index[w]);
        }
        sub.call_j.items[frame] = end;
        return null;
    }

    fn sub_close_comp(self: *Search, n: u32) Error!void {
        const sub = &self.sub;
        assert(sub.on_stack[n]);
        var start: usize = sub.stack.items.len;
        while (start > 0) {
            start -= 1;
            if (sub.stack.items[start] == n) break;
        }
        assert(sub.stack.items[start] == n);
        if (sub.comp_count >= invalid_id - 1) {
            @memset(sub.comp, invalid_id);
            sub.comp_count = 0;
        }
        const cid = sub.comp_count;
        sub.comp_count += 1;
        const members = sub.stack.items[start..];
        for (members) |w| {
            sub.on_stack[w] = false;
            sub.comp[w] = cid;
        }
        const s_start: u32 = @intCast(sub.scc_nodes.items.len);
        try sub.scc_nodes.appendSlice(self.chk.gpa, members);
        try sub.scc_ranges.append(self.chk.gpa, .{
            .start = s_start,
            .len = @intCast(members.len),
        });
        try sub.scc_cids.append(self.chk.gpa, cid);
        sub.stack.shrinkRetainingCapacity(start);
    }

    /// Finds an internal edge (optionally satisfying action formula `action`) in the component.
    fn find_edge(self: *Search, members: []const u32, cid: u32, action: ?TempId) Error!?Target {
        assert(members.len > 0);
        if (action) |x| assert(self.chk.pool.level(x) <= level_action);
        for (members) |m| {
            var j = self.prod.adj_begin(m);
            while (j < self.prod.adj_begin(m + 1)) : (j += 1) {
                if (!try self.internal(m, j, cid)) continue;
                if (action) |x| {
                    const s = self.prod.state_of(m);
                    if (!try self.chk.eval_pred(x, s, self.prod.adj_edge_of(j))) continue;
                }
                return .{ .node = m, .adj = j };
            }
        }
        return null;
    }

    /// Clears every still-pending literal of `rem` that holds at (`s`, `e`), recording `wit` for
    /// it in `sp_wit`; returns how many were newly satisfied.
    fn scan_pem_lits(
        self: *Search,
        rem: []u64,
        lits: []const TempId,
        s: u32,
        e: ?u32,
        wit: Target,
    ) Error!usize {
        assert(rem.len == mask_words_len(lits.len));
        assert(self.masks.sp_wit.items.len >= lits.len);
        var hit: usize = 0;
        for (rem, 0..) |*word_ptr, wi| {
            var w = word_ptr.*;
            while (w != 0) {
                const bit: usize = @ctz(w);
                w &= w - 1;
                const k = (wi << 6) + bit;
                if (try self.chk.eval_pred(lits[k], s, e)) {
                    self.masks.sp_wit.items[k] = wit;
                    mask_clear(rem, k);
                    hit += 1;
                }
            }
        }
        return hit;
    }

    fn collect_pem_ae_state(self: *Search, members: []const u32, lits: []const TempId) Error!bool {
        assert(members.len > 0);
        assert(lits.len <= invalid_id);
        if (lits.len == 0) return true;
        const gpa = self.chk.gpa;
        try self.masks.sp_ae_s.resize(gpa, mask_words_len(lits.len));
        try self.masks.sp_wit.resize(gpa, lits.len);
        const rem = self.masks.sp_ae_s.items;
        fill_mask_bits(rem, lits.len);
        var left = lits.len;
        for (members) |m| {
            const wit: Target = .{ .node = m, .adj = invalid_id };
            left -= try self.scan_pem_lits(rem, lits, self.prod.state_of(m), null, wit);
            if (left == 0) break;
        }
        if (left != 0) return false;
        try self.targets.appendSlice(gpa, self.masks.sp_wit.items[0..lits.len]);
        return true;
    }

    fn collect_pem_ae_action(
        self: *Search,
        members: []const u32,
        cid: u32,
        lits: []const TempId,
    ) Error!bool {
        assert(members.len > 0);
        assert(lits.len <= invalid_id);
        if (lits.len == 0) return true;
        const gpa = self.chk.gpa;
        try self.masks.sp_ae_a.resize(gpa, mask_words_len(lits.len));
        try self.masks.sp_wit.resize(gpa, lits.len);
        const rem = self.masks.sp_ae_a.items;
        fill_mask_bits(rem, lits.len);
        var left = lits.len;
        for (members) |m| {
            const s = self.prod.state_of(m);
            var j = self.prod.adj_begin(m);
            const end = self.prod.adj_begin(m + 1);
            while (j < end and left > 0) : (j += 1) {
                if (!try self.internal(m, j, cid)) continue;
                const e = self.prod.adj_edge_of(j);
                left -= try self.scan_pem_lits(rem, lits, s, e, .{ .node = m, .adj = j });
            }
            if (left == 0) break;
        }
        if (left != 0) return false;
        try self.targets.appendSlice(gpa, self.masks.sp_wit.items[0..lits.len]);
        return true;
    }

    fn collect_pem_targets(self: *Search, members: []const u32, cid: u32, pem: Pem) Error!bool {
        assert(members.len > 0);
        assert(pem.group < self.norm.groups.items.len);
        if (!try self.collect_pem_ae_state(members, self.norm.range_lits(pem.ae_state))) {
            return false;
        }
        return self.collect_pem_ae_action(members, cid, self.norm.range_lits(pem.ae_action));
    }

    fn goal_reached(self: *const Search, goal: Goal, n: u32) bool {
        assert(n < self.active_comp.len);
        assert(self.active_comp.len == self.index.len);
        return switch (goal) {
            .component => |cid| self.active_comp[n] == cid,
            .node => |target| n == target,
        };
    }

    /// Breadth-first shortest path into `path_nodes`/`path_edges` (live-graph edge indices).
    /// `inside` restricts the walk to `ea`-respecting edges of component `cid`; `min_one`
    /// requires a path of at least one edge.
    fn ensure_bfs_bufs(self: *Search) Error!void {
        const n = self.prod.node_count();
        assert(n > 0);
        assert(self.prev.len == self.prev_e.len);
        if (self.prev.len > 0) return;
        const gpa = self.chk.gpa;
        const prev = try gpa.alloc(i64, n);
        errdefer gpa.free(prev);
        const prev_e = try gpa.alloc(u32, n);
        self.prev = prev;
        self.prev_e = prev_e;
    }

    fn bfs_from_inits(self: *Search, cid: u32) Error!bool {
        assert(self.prod.has_inits);
        assert(cid < self.comp_count or self.active_comp.ptr != self.comp.ptr);
        if (!self.prod.live_view or self.prod.init_part == self.prod.loop_part) {
            return self.bfs(self.prod.inits(), .{ .component = cid }, null, false);
        }
        try self.ensure_bfs_bufs();
        @memset(self.prev, unvisited);
        self.queue.clearRetainingCapacity();
        const live = self.chk.live;
        for (self.chk.csr.init_indices) |s0| {
            if (!try state_sat_particle(self.chk, self.tab, s0, self.prod.init_part)) continue;
            var e: u32 = live.edge_start[s0];
            while (e < live.edge_start[s0 + 1]) : (e += 1) {
                const t = live.edge_to[e];
                if (!self.prod.is_loop_init(t) or self.prev[t] != unvisited) continue;
                self.prev[t] = -3 - @as(i64, s0);
                self.prev_e[t] = e;
                try self.queue.append(self.chk.gpa, t);
            }
        }
        return self.bfs_drain(.{ .component = cid }, null);
    }

    fn bfs(self: *Search, from: []const u32, goal: Goal, cid: ?u32, min_one: bool) Error!bool {
        assert(from.len > 0);
        try self.ensure_bfs_bufs();
        assert(self.prev.len == self.prod.node_count());
        @memset(self.prev, unvisited);
        self.queue.clearRetainingCapacity();
        for (from) |f| {
            if (!self.prod.is_active(f)) continue;
            if (!min_one) {
                if (self.prev[f] == unvisited) {
                    self.prev[f] = path_root;
                    try self.queue.append(self.chk.gpa, f);
                }
            } else {
                try self.bfs_expand(f, -3 - @as(i64, f), cid);
            }
        }
        return self.bfs_drain(goal, cid);
    }

    fn bfs_drain(self: *Search, goal: Goal, cid: ?u32) Error!bool {
        assert(self.prev.len == self.prod.node_count());
        assert(self.queue.items.len <= self.prev.len);
        var head: usize = 0;
        while (head < self.queue.items.len) : (head += 1) {
            const n = self.queue.items[head];
            if (self.goal_reached(goal, n)) {
                try self.bfs_path(n);
                return true;
            }
            try self.bfs_expand(n, n, cid);
        }
        return false;
    }

    fn bfs_expand(self: *Search, n: u32, link: i64, cid: ?u32) Error!void {
        assert(n < self.prev.len);
        assert(link != unvisited);
        var j = self.prod.adj_begin(n);
        while (j < self.prod.adj_begin(n + 1)) : (j += 1) {
            const w = self.prod.adj_to_of(j);
            if (!self.prod.is_active(w)) continue;
            if (cid) |c| {
                if (!try self.internal(n, j, c)) continue;
            }
            if (self.prev[w] != unvisited) continue;
            self.prev[w] = link;
            self.prev_e[w] = self.prod.adj_edge_of(j);
            try self.queue.append(self.chk.gpa, w);
        }
    }

    fn bfs_path(self: *Search, goal: u32) Error!void {
        assert(self.prev[goal] != unvisited);
        const gpa = self.chk.gpa;
        self.path_nodes.clearRetainingCapacity();
        self.path_edges.clearRetainingCapacity();
        var x = goal;
        var steps: u32 = 0;
        while (steps < self.prev.len + 1) : (steps += 1) {
            try self.path_nodes.append(gpa, x);
            const p = self.prev[x];
            if (p == path_root) break;
            try self.path_edges.append(gpa, self.prev_e[x]);
            if (p <= -3) {
                try self.path_nodes.append(gpa, @intCast(-3 - p));
                break;
            }
            x = @intCast(p);
        }
        assert(self.path_nodes.items.len == self.path_edges.items.len + 1);
        std.mem.reverse(u32, self.path_nodes.items);
        std.mem.reverse(u32, self.path_edges.items);
    }

    fn append_path(self: *Search) Error!void {
        assert(self.path_nodes.items.len == self.path_edges.items.len + 1);
        assert(self.cyc_nodes.items.len > 0);
        try self.cyc_nodes.appendSlice(self.chk.gpa, self.path_nodes.items[1..]);
        try self.cyc_edges.appendSlice(self.chk.gpa, self.path_edges.items);
    }

    fn counterexample(self: *Search, cid: u32) Error!Counterexample {
        const gpa = self.chk.gpa;
        assert(self.prod.has_inits);
        if (!try self.bfs_from_inits(cid)) return error.InternalNoPath;
        self.pre_nodes.clearRetainingCapacity();
        self.pre_edges.clearRetainingCapacity();
        try self.pre_nodes.appendSlice(gpa, self.path_nodes.items);
        try self.pre_edges.appendSlice(gpa, self.path_edges.items);
        const entry = self.pre_nodes.items[self.pre_nodes.items.len - 1];
        self.cyc_nodes.clearRetainingCapacity();
        self.cyc_edges.clearRetainingCapacity();
        try self.cyc_nodes.append(gpa, entry);
        var cur = entry;
        for (self.targets.items) |t| {
            if (cur != t.node) {
                const from = [1]u32{cur};
                const found = try self.bfs(&from, .{ .node = t.node }, cid, false);
                if (!found) return error.InternalNoPath;
                try self.append_path();
                cur = t.node;
            }
            if (t.adj != invalid_id) {
                cur = self.prod.adj_to_of(t.adj);
                try self.cyc_nodes.append(gpa, cur);
                try self.cyc_edges.append(gpa, self.prod.adj_edge_of(t.adj));
            }
        }
        if (cur != entry or self.cyc_edges.items.len == 0) {
            const from = [1]u32{cur};
            const found = try self.bfs(&from, .{ .node = entry }, cid, cur == entry);
            if (!found) return error.InternalNoPath;
            try self.append_path();
        }
        assert(self.cyc_nodes.items.len == self.cyc_edges.items.len + 1);
        return self.project();
    }

    fn is_nonstutter_self_loop(self: *Search, state: u32, edge: u32) Error!bool {
        const live = self.chk.live;
        assert(state < live.state_count);
        assert(edge >= live.edge_start[state] and edge < live.edge_start[state + 1]);
        assert(live.edge_to[edge] == state);
        if (live.edge_act[edge] < 0) return false;
        if (live.edge_csr.len > 0) return live.edge_csr[edge] != invalid_id;
        var stutter_e: u32 = invalid_id;
        var e: u32 = live.edge_start[state];
        while (e < live.edge_start[state + 1]) : (e += 1) {
            if (live.edge_act[e] < 0) {
                stutter_e = e;
                break;
            }
        }
        if (stutter_e == invalid_id) return true;
        for (self.chk.pool.atoms.items, 0..) |info, idx| {
            if (info.kind != .action_pred) continue;
            const act_edge_ok = try self.chk.eval_edge_atom(@intCast(idx), info, state, edge);
            const act_st_ok = try self.chk.eval_edge_atom(@intCast(idx), info, state, stutter_e);
            if (act_edge_ok != act_st_ok) return true;
        }
        return false;
    }

    /// Projects the product lasso onto graph states, collapsing stuttering steps while
    /// preserving non-stuttering self-loops (such as symmetry quotient edges).
    fn project(self: *Search) Error!Counterexample {
        assert(self.pre_nodes.items.len >= 1);
        assert(self.cyc_nodes.items.len >= 2);
        const gpa = self.chk.gpa;
        const live = self.chk.live;
        var states: std.ArrayList(u32) = .empty;
        errdefer states.deinit(gpa);
        var actions: std.ArrayList(i32) = .empty;
        errdefer actions.deinit(gpa);
        var last: u32 = invalid_id;
        for (self.pre_nodes.items, 0..) |n, i| {
            const st = self.prod.state_of(n);
            const is_loop = i > 0 and st == last and
                try self.is_nonstutter_self_loop(st, self.pre_edges.items[i - 1]);
            if (st == last and !is_loop) continue;
            last = st;
            try states.append(gpa, last);
            const act = if (i == 0) -1 else live.edge_act[self.pre_edges.items[i - 1]];
            try actions.append(gpa, act);
        }
        const loop_start = states.items.len - 1;
        var loop_action: i32 = -1;
        const cyc = self.cyc_nodes.items;
        for (cyc[1..], 1..) |n, i| {
            const st = self.prod.state_of(n);
            const edge = self.cyc_edges.items[i - 1];
            const is_loop = st == last and try self.is_nonstutter_self_loop(st, edge);
            if (st == last and !is_loop) continue;
            const act = live.edge_act[edge];
            if (i == cyc.len - 1) {
                loop_action = act;
                break;
            }
            last = st;
            try states.append(gpa, last);
            try actions.append(gpa, act);
        }
        const tail = states.items.len - 1;
        const closes = states.items[tail] == states.items[loop_start];
        if (loop_action < 0 and tail > loop_start and closes) {
            loop_action = actions.pop().?;
            _ = states.pop();
        }
        const stutter = states.items.len - 1 == loop_start and loop_action < 0;
        assert(states.items.len == actions.items.len);
        const actions_owned = try actions.toOwnedSlice(gpa);
        errdefer gpa.free(actions_owned);
        return .{
            .states = try states.toOwnedSlice(gpa),
            .actions = actions_owned,
            .loop_to = if (stutter) -1 else @intCast(loop_start),
            .loop_action = loop_action,
        };
    }
};

// ---- on-the-fly pure-safety temporal monitor (K13) ----

/// Whether `neg_simp` (negated property in simplified NNF) is a pure co-safety formula:
/// no `[]` operator and no action-level atom anywhere (so any violation has a finite witness
/// reaching a tableau particle with `next.len == 0`).
fn is_safety_neg(gpa: std.mem.Allocator, pool: *const TempExprPool, root: TempId) Error!bool {
    assert(root < pool.nodes.items.len);
    const rn = pool.node(root);
    if (rn.kind == .bool_const) return rn.a == 1;
    var stack: std.ArrayList(TempId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, root);
    var steps: u32 = 0;
    while (stack.pop()) |x| : (steps += 1) {
        if (steps >= steps_max) return error.StepLimitExceeded;
        const n = pool.node(x);
        switch (n.kind) {
            .always => return false,
            .atom => if (n.level == level_action) return false,
            .not_op, .eventually => try stack.append(gpa, n.a),
            .and_op, .or_op => try stack.appendSlice(gpa, pool.kids_of(x)),
            .bool_const => {},
        }
    }
    assert(stack.items.len == 0);
    return true;
}

/// If `prop` is a pure-safety temporal property, returns the particle tableau for `~prop`;
/// otherwise returns `null` (so `prop` stays in full liveness checking).
pub fn build_safety_tableau(
    gpa: std.mem.Allocator,
    pool: *TempExprPool,
    prop: TempId,
) Error!?Tableau {
    assert(prop < pool.nodes.items.len);
    const neg = try pool.negate(gpa, prop);
    var rw = Rewriter.init(gpa, pool);
    defer rw.deinit();
    const nnf = try rw.run(.pos, neg);
    if (!try is_safety_neg(gpa, pool, nnf)) return null;
    const simp = try rw.run(.simp, nnf);
    if (!try is_safety_neg(gpa, pool, simp)) return null;
    const tab = try build_tableau(gpa, pool, simp);
    assert(tab.form_ids.items.len > 0);
    return tab;
}

pub const SafetyEval = struct {
    ctx: *const anyopaque,
    eval_atom_fn: *const fn (ctx: *const anyopaque, state_id: u32, atom_id: u32) EvalError!bool,

    pub fn eval_atom(self: SafetyEval, state_id: u32, atom_id: u32) EvalError!bool {
        assert(atom_id < invalid_id);
        assert(@intFromPtr(self.ctx) != 0);
        return self.eval_atom_fn(self.ctx, state_id, atom_id);
    }
};

/// Evaluates a state-level temporal node (`pool.level(root) <= level_state`) at `state_id`
/// using a fixed stack (zero heap allocations).
pub fn eval_state_temp(
    pool: *const TempExprPool,
    root: TempId,
    state_id: u32,
    ev: SafetyEval,
) Error!bool {
    assert(root < pool.nodes.items.len);
    assert(pool.level(root) <= level_state);
    var stack: [64]EvalFrame = undefined;
    var sp: usize = 1;
    stack[0] = .{ .node = root, .next_kid = 0 };
    var last = false;
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= steps_max) return error.StepLimitExceeded;
        const top = &stack[sp - 1];
        const n = pool.node(top.node);
        switch (n.kind) {
            .bool_const => {
                last = n.a == 1;
                sp -= 1;
            },
            .atom => {
                const info = pool.atoms.items[n.a];
                if (info.kind == .action_pred) return error.ActionInStatePosition;
                last = try ev.eval_atom(state_id, info.ext_id);
                sp -= 1;
            },
            .not_op => if (top.next_kid == 0) {
                if (sp == stack.len) return error.StepLimitExceeded;
                top.next_kid = 1;
                stack[sp] = .{ .node = n.a, .next_kid = 0 };
                sp += 1;
            } else {
                last = !last;
                sp -= 1;
            },
            .and_op, .or_op => {
                assert(n.kids_len >= 2);
                const is_and = n.kind == .and_op;
                if ((top.next_kid > 0 and last != is_and) or top.next_kid == n.kids_len) {
                    sp -= 1;
                } else {
                    if (sp == stack.len) return error.StepLimitExceeded;
                    const kid = pool.kids.items[n.kids_start + top.next_kid];
                    top.next_kid += 1;
                    stack[sp] = .{ .node = kid, .next_kid = 0 };
                    sp += 1;
                }
            },
            .always, .eventually => unreachable,
        }
    }
    return last;
}

/// Returns true iff at least one initial particle of `tab` is consistent with `state_id`.
pub fn tableau_matches_state(
    pool: *const TempExprPool,
    tab: *const Tableau,
    state_id: u32,
    ev: SafetyEval,
) Error!bool {
    assert(tab.form_ids.items.len > 0);
    assert(pool.nodes.items.len < invalid_id);
    for (tab.init.items) |p| {
        var ok = true;
        for (tab.preds_of(p)) |pred| {
            if (pool.level(pred) > level_state) return error.ActionInStatePosition;
            if (!try eval_state_temp(pool, pred, state_id, ev)) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

/// If a group's negated residual formula `tf` requires reaching a state predicate `R` (`<>R`
/// alone or as a conjunct of `tf`), returns `R`. When no state reachable from the initial states
/// matching `tab` satisfies `R`, the group cannot have any violating behavior (under any fairness).
pub fn match_init_safety_tf(pool: *const TempExprPool, tf: TempId) ?TempId {
    assert(tf < pool.nodes.items.len);
    assert(pool.nodes.items.len < invalid_id);
    const n = pool.node(tf);
    if (n.kind == .eventually and pool.level(n.a) <= level_state) return n.a;
    if (n.kind == .and_op) {
        for (pool.kids_of(tf)) |k| {
            const kn = pool.node(k);
            if (kn.kind == .eventually and pool.level(kn.a) <= level_state) return kn.a;
        }
    }
    return null;
}

pub const SafetyHit = struct {
    prop_idx: u32,
    states: []u32,
    actions: []i32,

    pub fn deinit(self: *SafetyHit, gpa: std.mem.Allocator) void {
        assert(self.states.len == self.actions.len);
        assert(self.states.len > 0);
        gpa.free(self.states);
        gpa.free(self.actions);
        self.* = undefined;
    }
};

const PartNode = struct { part: u32, next: u32 };
const EdgeNode = struct { to: u32, act: i32, next: u32 };
const ParentLink = struct { prev_state: u32, prev_part: u32, act: i32 };
const PairItem = struct { state: u32, part: u32 };

/// Tracks one pure-safety temporal property's `(state, particle)` reachability on the fly.
pub const SafetyTracker = struct {
    prop_idx: u32,
    tab: Tableau,
    state_parts: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    part_nodes: std.ArrayList(PartNode) = .empty,
    parents: std.AutoHashMapUnmanaged(u64, ParentLink) = .empty,
    work: std.ArrayList(PairItem) = .empty,

    pub fn deinit(self: *SafetyTracker, gpa: std.mem.Allocator) void {
        assert(self.part_nodes.items.len >= self.state_parts.count());
        assert(self.parents.count() <= self.part_nodes.items.len);
        self.tab.deinit(gpa);
        self.state_parts.deinit(gpa);
        self.part_nodes.deinit(gpa);
        self.parents.deinit(gpa);
        self.work.deinit(gpa);
    }

    pub fn reset(self: *SafetyTracker) void {
        assert(self.tab.form_ids.items.len > 0);
        self.state_parts.clearRetainingCapacity();
        self.part_nodes.clearRetainingCapacity();
        self.parents.clearRetainingCapacity();
        self.work.clearRetainingCapacity();
        assert(self.parents.count() == 0);
    }

    fn pair_key(state: u32, part: u32) u64 {
        assert(state != invalid_id);
        assert(part != invalid_id);
        return (@as(u64, state) << 32) | part;
    }

    fn record_pair(
        self: *SafetyTracker,
        gpa: std.mem.Allocator,
        state: u32,
        part: u32,
        link: ParentLink,
    ) Error!bool {
        assert(state != invalid_id);
        const key = pair_key(state, part);
        if (self.parents.contains(key)) return false;
        try self.parents.put(gpa, key, link);
        const head = self.state_parts.get(state) orelse invalid_id;
        const idx: u32 = @intCast(self.part_nodes.items.len);
        try self.part_nodes.append(gpa, .{ .part = part, .next = head });
        try self.state_parts.put(gpa, state, idx);
        return true;
    }

    fn reconstruct(
        self: *const SafetyTracker,
        gpa: std.mem.Allocator,
        src_state: u32,
        src_part: u32,
        end_state: u32,
        end_act: i32,
    ) Error!SafetyHit {
        assert(end_act >= -1);
        var states: std.ArrayList(u32) = .empty;
        errdefer states.deinit(gpa);
        var actions: std.ArrayList(i32) = .empty;
        errdefer actions.deinit(gpa);
        try states.append(gpa, end_state);
        try actions.append(gpa, end_act);
        var cur_s = src_state;
        var cur_p = src_part;
        var guard: u32 = 0;
        while (cur_s != invalid_id) : (guard += 1) {
            if (guard >= steps_max) return error.StepLimitExceeded;
            const link = self.parents.get(pair_key(cur_s, cur_p)).?;
            try states.append(gpa, cur_s);
            try actions.append(gpa, link.act);
            cur_s = link.prev_state;
            cur_p = link.prev_part;
        }
        std.mem.reverse(u32, states.items);
        std.mem.reverse(i32, actions.items);
        assert(states.items.len == actions.items.len);
        const acts_owned = try actions.toOwnedSlice(gpa);
        errdefer gpa.free(acts_owned);
        return .{
            .prop_idx = self.prop_idx,
            .states = try states.toOwnedSlice(gpa),
            .actions = acts_owned,
        };
    }
};

/// On-the-fly monitor for all pure-safety temporal properties during BFS.
pub const SafetyMonitor = struct {
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    trackers: std.ArrayList(SafetyTracker) = .empty,
    edge_head: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    edge_nodes: std.ArrayList(EdgeNode) = .empty,
    atom_cache: std.AutoHashMapUnmanaged(u64, bool) = .empty,
    eval_stack: std.ArrayList(EvalFrame) = .empty,
    skip_atom_cache: bool = false,

    pub fn init(gpa: std.mem.Allocator, pool: *const TempExprPool) SafetyMonitor {
        assert(pool.nodes.items.len < invalid_id);
        assert(pool.atoms.items.len < invalid_id);
        return .{ .gpa = gpa, .pool = pool };
    }

    pub fn deinit(self: *SafetyMonitor) void {
        assert(self.edge_nodes.items.len >= self.edge_head.count());
        assert(self.eval_stack.items.len == 0);
        for (self.trackers.items) |*tr| tr.deinit(self.gpa);
        self.trackers.deinit(self.gpa);
        self.edge_head.deinit(self.gpa);
        self.edge_nodes.deinit(self.gpa);
        self.atom_cache.deinit(self.gpa);
        self.eval_stack.deinit(self.gpa);
    }

    pub fn reset(self: *SafetyMonitor) void {
        assert(self.eval_stack.items.len == 0);
        self.edge_head.clearRetainingCapacity();
        self.edge_nodes.clearRetainingCapacity();
        self.atom_cache.clearRetainingCapacity();
        for (self.trackers.items) |*tr| tr.reset();
        assert(self.edge_nodes.items.len == 0);
    }

    pub fn add_tracker(self: *SafetyMonitor, prop_idx: u32, tab: Tableau) Error!void {
        assert(tab.form_ids.items.len > 0);
        assert(prop_idx < invalid_id);
        try self.trackers.append(self.gpa, .{ .prop_idx = prop_idx, .tab = tab });
    }

    /// Checks all pure-safety trackers directly over a recorded `CsrGraph` in BFS order without
    /// duplicating graph edges into `edge_head`/`edge_nodes`.
    pub fn check_graph(
        self: *SafetyMonitor,
        graph: *const types.CsrGraph,
        ev: SafetyEval,
        skip_atom_cache: bool,
    ) Error!?SafetyHit {
        assert(self.trackers.items.len > 0);
        assert(self.eval_stack.items.len == 0);
        if (graph.state_count == 0) return null;
        self.reset();
        const prev_skip = self.skip_atom_cache;
        self.skip_atom_cache = skip_atom_cache;
        defer self.skip_atom_cache = prev_skip;
        for (self.trackers.items) |*tr| {
            if (try self.check_tracker_graph(tr, graph, ev)) |hit| return hit;
        }
        return null;
    }

    fn check_tracker_graph(
        self: *SafetyMonitor,
        tr: *SafetyTracker,
        graph: *const types.CsrGraph,
        ev: SafetyEval,
    ) Error!?SafetyHit {
        assert(tr.work.items.len == 0);
        assert(graph.offsets.len == graph.state_count + 1);
        for (graph.init_indices) |s| {
            for (tr.tab.init.items) |p| {
                if (!try self.particle_holds(&tr.tab, p, s, ev)) continue;
                if (tr.tab.particles.items[p].next.len == 0) {
                    tr.work.clearRetainingCapacity();
                    return try tr.reconstruct(self.gpa, invalid_id, invalid_id, s, -1);
                }
                if (try tr.record_pair(self.gpa, s, p, .{
                    .prev_state = invalid_id,
                    .prev_part = invalid_id,
                    .act = -1,
                })) {
                    try tr.work.append(self.gpa, .{ .state = s, .part = p });
                }
            }
        }
        var head: usize = 0;
        while (head < tr.work.items.len) : (head += 1) {
            const item = tr.work.items[head];
            var e = graph.offsets[item.state];
            const e_end = graph.offsets[item.state + 1];
            while (e < e_end) : (e += 1) {
                if (try self.try_transition(
                    tr,
                    item.state,
                    item.part,
                    graph.edges[e],
                    graph.edge_acts[e],
                    ev,
                )) |hit| {
                    tr.work.clearRetainingCapacity();
                    return hit;
                }
            }
        }
        tr.work.clearRetainingCapacity();
        return null;
    }

    pub fn on_init(
        self: *SafetyMonitor,
        state_id: u32,
        ev: SafetyEval,
    ) Error!?SafetyHit {
        assert(self.trackers.items.len > 0);
        assert(self.eval_stack.items.len == 0);
        for (self.trackers.items) |*tr| {
            for (tr.tab.init.items) |p| {
                if (!try self.particle_holds(&tr.tab, p, state_id, ev)) continue;
                if (tr.tab.particles.items[p].next.len == 0) {
                    return try tr.reconstruct(self.gpa, invalid_id, invalid_id, state_id, -1);
                }
                if (state_id != invalid_id) {
                    _ = try tr.record_pair(self.gpa, state_id, p, .{
                        .prev_state = invalid_id,
                        .prev_part = invalid_id,
                        .act = -1,
                    });
                }
            }
        }
        return null;
    }

    pub fn on_step(
        self: *SafetyMonitor,
        src_id: u32,
        dst_id: u32,
        act: i32,
        ev: SafetyEval,
    ) Error!?SafetyHit {
        assert(src_id != invalid_id);
        assert(self.trackers.items.len > 0);
        if (dst_id != invalid_id) {
            const head = self.edge_head.get(src_id) orelse invalid_id;
            const idx: u32 = @intCast(self.edge_nodes.items.len);
            try self.edge_nodes.append(self.gpa, .{ .to = dst_id, .act = act, .next = head });
            try self.edge_head.put(self.gpa, src_id, idx);
        }
        for (self.trackers.items) |*tr| {
            if (try self.step_tracker(tr, src_id, dst_id, act, ev)) |hit| return hit;
        }
        return null;
    }

    fn step_tracker(
        self: *SafetyMonitor,
        tr: *SafetyTracker,
        src_id: u32,
        dst_id: u32,
        act: i32,
        ev: SafetyEval,
    ) Error!?SafetyHit {
        assert(src_id != invalid_id);
        assert(tr.work.items.len == 0);
        var node = tr.state_parts.get(src_id) orelse invalid_id;
        while (node != invalid_id) {
            const p = tr.part_nodes.items[node].part;
            node = tr.part_nodes.items[node].next;
            if (try self.try_transition(tr, src_id, p, dst_id, act, ev)) |hit| {
                tr.work.clearRetainingCapacity();
                return hit;
            }
        }
        var steps: u32 = 0;
        while (tr.work.pop()) |item| : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            var en = self.edge_head.get(item.state) orelse invalid_id;
            while (en != invalid_id) {
                const edge = self.edge_nodes.items[en];
                en = edge.next;
                if (try self.try_transition(
                    tr,
                    item.state,
                    item.part,
                    edge.to,
                    edge.act,
                    ev,
                )) |hit| {
                    tr.work.clearRetainingCapacity();
                    return hit;
                }
            }
        }
        return null;
    }

    fn try_transition(
        self: *SafetyMonitor,
        tr: *SafetyTracker,
        src_id: u32,
        p: u32,
        dst_id: u32,
        act: i32,
        ev: SafetyEval,
    ) Error!?SafetyHit {
        assert(src_id != invalid_id);
        assert(p < tr.tab.particles.items.len);
        for (tr.tab.succ_of(p)) |q| {
            if (dst_id != invalid_id and tr.parents.contains(SafetyTracker.pair_key(dst_id, q))) {
                continue;
            }
            if (!try self.particle_holds(&tr.tab, q, dst_id, ev)) continue;
            if (tr.tab.particles.items[q].next.len == 0) {
                return try tr.reconstruct(self.gpa, src_id, p, dst_id, act);
            }
            if (dst_id != invalid_id) {
                if (try tr.record_pair(self.gpa, dst_id, q, .{
                    .prev_state = src_id,
                    .prev_part = p,
                    .act = act,
                })) {
                    try tr.work.append(self.gpa, .{ .state = dst_id, .part = q });
                }
            }
        }
        return null;
    }

    fn particle_holds(
        self: *SafetyMonitor,
        tab: *const Tableau,
        p: u32,
        state_id: u32,
        ev: SafetyEval,
    ) Error!bool {
        assert(p < tab.particles.items.len);
        assert(self.eval_stack.items.len == 0);
        for (tab.preds_of(p)) |pred| {
            if (!try self.eval_pred(pred, state_id, ev)) return false;
        }
        return true;
    }

    fn eval_pred(
        self: *SafetyMonitor,
        root: TempId,
        state_id: u32,
        ev: SafetyEval,
    ) Error!bool {
        assert(self.pool.level(root) <= level_state);
        self.eval_stack.clearRetainingCapacity();
        defer self.eval_stack.clearRetainingCapacity();
        try self.eval_stack.append(self.gpa, .{ .node = root, .next_kid = 0 });
        var last = false;
        var steps: u32 = 0;
        while (self.eval_stack.items.len > 0) : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            const top = &self.eval_stack.items[self.eval_stack.items.len - 1];
            const n = self.pool.node(top.node);
            switch (n.kind) {
                .bool_const => {
                    last = n.a == 1;
                    _ = self.eval_stack.pop();
                },
                .atom => {
                    last = try self.eval_state_atom(n.a, state_id, ev);
                    _ = self.eval_stack.pop();
                },
                .not_op => if (top.next_kid == 0) {
                    top.next_kid = 1;
                    try self.eval_stack.append(self.gpa, .{ .node = n.a, .next_kid = 0 });
                } else {
                    last = !last;
                    _ = self.eval_stack.pop();
                },
                .and_op, .or_op => {
                    assert(n.kids_len >= 2);
                    const is_and = n.kind == .and_op;
                    if ((top.next_kid > 0 and last != is_and) or top.next_kid == n.kids_len) {
                        _ = self.eval_stack.pop();
                    } else {
                        const kid = self.pool.kids.items[n.kids_start + top.next_kid];
                        top.next_kid += 1;
                        try self.eval_stack.append(self.gpa, .{ .node = kid, .next_kid = 0 });
                    }
                },
                .always, .eventually => unreachable,
            }
        }
        return last;
    }

    fn eval_state_atom(
        self: *SafetyMonitor,
        atom_index: u32,
        state_id: u32,
        ev: SafetyEval,
    ) Error!bool {
        assert(atom_index < self.pool.atoms.items.len);
        const info = self.pool.atoms.items[atom_index];
        assert(info.kind != .action_pred);
        if (state_id != invalid_id and !self.skip_atom_cache) {
            const key = (@as(u64, state_id) << 32) | atom_index;
            if (self.atom_cache.get(key)) |cached| return cached;
            const v = try ev.eval_atom(state_id, info.ext_id);
            try self.atom_cache.put(self.gpa, key, v);
            return v;
        }
        return ev.eval_atom(state_id, info.ext_id);
    }
};

// ---- tests ----

const testing = std.testing;

const TestEdge = struct {
    src: u32,
    dst: u32,
    act: i32,
};

fn test_graph(
    gpa: std.mem.Allocator,
    state_count: u32,
    inits: []const u32,
    edges: []const TestEdge,
) !types.CsrGraph {
    assert(state_count > 0);
    assert(inits.len > 0);
    const offsets = try gpa.alloc(u32, state_count + 1);
    @memset(offsets, 0);
    for (edges) |e| offsets[e.src + 1] += 1;
    var s: u32 = 0;
    while (s < state_count) : (s += 1) offsets[s + 1] += offsets[s];
    const dst = try gpa.alloc(u32, edges.len);
    const acts = try gpa.alloc(i32, edges.len);
    const fill = try gpa.alloc(u32, state_count);
    defer gpa.free(fill);
    @memcpy(fill, offsets[0..state_count]);
    for (edges) |e| {
        dst[fill[e.src]] = e.dst;
        acts[fill[e.src]] = e.act;
        fill[e.src] += 1;
    }
    const level = try gpa.alloc(u32, state_count);
    @memset(level, 0);
    const parent = try gpa.alloc(u32, state_count);
    @memset(parent, invalid_id);
    const in_act = try gpa.alloc(i32, state_count);
    @memset(in_act, -1);
    const graph: types.CsrGraph = .{
        .state_count = state_count,
        .init_indices = try gpa.dupe(u32, inits),
        .offsets = offsets,
        .edges = dst,
        .edge_acts = acts,
        .parent = parent,
        .level = level,
        .in_act = in_act,
    };
    graph.validate();
    return graph;
}

/// Synthetic model: state predicates and ENABLED atoms are bitmasks over state indices; an action
/// atom `<<A>>` holds on an edge labelled with its action that changes the state.
const TestModel = struct {
    state_truth: []const u32,
    enabled_truth: []const u32,
    angle_act: []const i32,

    fn evaluator(self: *const TestModel) GraphEvaluator {
        assert(self.state_truth.len < 32);
        assert(self.angle_act.len < 32);
        return .{
            .ctx = self,
            .state_atom_fn = state_atom,
            .action_atom_fn = action_atom,
            .enabled_angle_fn = enabled_angle,
        };
    }

    fn state_atom(ctx: *const anyopaque, state_idx: u32, atom_id: u32) EvalError!bool {
        const self: *const TestModel = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.state_truth.len);
        assert(state_idx < 32);
        return (self.state_truth[atom_id] >> @intCast(state_idx)) & 1 == 1;
    }

    fn enabled_angle(ctx: *const anyopaque, state_idx: u32, atom_id: u32) EvalError!bool {
        const self: *const TestModel = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.enabled_truth.len);
        assert(state_idx < 32);
        return (self.enabled_truth[atom_id] >> @intCast(state_idx)) & 1 == 1;
    }

    fn action_atom(
        ctx: *const anyopaque,
        src: u32,
        dst: u32,
        act_id: i32,
        _: u32,
        atom_id: u32,
    ) EvalError!bool {
        const self: *const TestModel = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.angle_act.len);
        assert(src < 32);
        return act_id == self.angle_act[atom_id] and src != dst;
    }
};

fn expect_violation(verdict: Verdict) !Counterexample {
    switch (verdict) {
        .violated => |cx| {
            assert(cx.states.len == cx.actions.len);
            assert(cx.states.len > 0);
            return cx;
        },
        .satisfied => return error.TestExpectedViolation,
    }
}

test "pool hash-conses, folds constants and flattens junctions" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 7);
    const q = try pool.add_atom(gpa, .state_pred, 8);
    const p_again = try pool.add_atom(gpa, .state_pred, 7);
    try testing.expectEqual(p, p_again);
    try testing.expectEqual(p, try pool.negate(gpa, try pool.negate(gpa, p)));
    const t = try pool.bool_const(gpa, true);
    try testing.expectEqual(t, try pool.disj2(gpa, p, t));
    try testing.expectEqual(p, try pool.conj2(gpa, p, t));
    const pq = try pool.conj2(gpa, p, q);
    const pq_again = try pool.conj2(gpa, p, q);
    try testing.expectEqual(pq, pq_again);
    const nested = try pool.conj2(gpa, pq, try pool.add_atom(gpa, .state_pred, 9));
    try testing.expectEqual(@as(usize, 3), pool.kids_of(nested).len);
    try testing.expectEqual(TempKind.always, pool.node(try pool.always(gpa, t)).kind);
    const act = try pool.add_atom(gpa, .action_pred, 1);
    try testing.expectEqual(level_action, pool.level(try pool.disj2(gpa, p, act)));
    try testing.expectEqual(level_temporal, pool.level(try pool.eventually(gpa, p)));
    for (0..600) |i| _ = try pool.add_atom(gpa, .state_pred, @intCast(100 + i));
    try testing.expectEqual(p, try pool.add_atom(gpa, .state_pred, 7));
}

test "normalize: []<> and <>[] become PEM constraints" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const q = try pool.add_atom(gpa, .state_pred, 1);
    const ae = try pool.always(gpa, try pool.eventually(gpa, p));
    const ea = try pool.eventually(gpa, try pool.always(gpa, q));
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{ ae, ea });
    defer norm.deinit(gpa);
    // ~([]<>p /\ <>[]q) = <>[]~p \/ []<>~q: two PEMs sharing the trivial tableau.
    try testing.expectEqual(@as(usize, 2), norm.pems.items.len);
    try testing.expectEqual(@as(u32, 1), norm.branch_count());
    const first = norm.pems.items[0];
    try testing.expectEqual(@as(u32, 1), first.ea.len);
    try testing.expectEqual(try pool.negate(gpa, p), norm.range_lits(first.ea)[0]);
    const second = norm.pems.items[1];
    try testing.expectEqual(@as(u32, 1), second.ae_state.len);
    try testing.expectEqual(try pool.negate(gpa, q), norm.range_lits(second.ae_state)[0]);
    try testing.expectEqual(try pool.bool_const(gpa, true), norm.groups.items[0].tf);
}

test "normalize: WF and SF fairness split into action constraints" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const en = try pool.add_atom(gpa, .enabled_angle, 0);
    const ang = try pool.add_atom(gpa, .action_pred, 0);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const wf = try pool.weak_fair(gpa, en, ang);
    const sf = try pool.strong_fair(gpa, en, ang);
    const prop = try pool.always(gpa, try pool.eventually(gpa, p));
    var weak = try normalize_temporal(gpa, &pool, &.{wf}, &.{prop});
    defer weak.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), weak.pems.items.len);
    try testing.expectEqual(@as(u32, 1), weak.pems.items[0].ae_action.len);
    try testing.expectEqual(@as(u32, 1), weak.pems.items[0].ea.len);
    var strong = try normalize_temporal(gpa, &pool, &.{sf}, &.{prop});
    defer strong.deinit(gpa);
    // SF = <>[]~en \/ []<>ang: kept as a single Streett pair on 1 PEM instead of 2^k DNF split.
    try testing.expectEqual(@as(usize, 1), strong.pems.items.len);
    try testing.expectEqual(@as(u32, 1), strong.branch_count());
    try testing.expectEqual(@as(u32, 1), strong.pems.items[0].ea.len);
    try testing.expectEqual(@as(u32, 1), strong.pems.items[0].streett.len);
    const bare = try pool.always(gpa, ang);
    const outcome = normalize_temporal(gpa, &pool, &.{}, &.{bare});
    try testing.expectError(error.ActionOutsideFairness, outcome);
}

test "normalize: ~> builds a tableau with a promise" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const q = try pool.add_atom(gpa, .state_pred, 1);
    const lt = try pool.leads_to(gpa, p, q);
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{lt});
    defer norm.deinit(gpa);
    try testing.expectEqual(@as(u32, 1), norm.branch_count());
    const tab = &norm.groups.items[0].tableau;
    try testing.expectEqual(@as(usize, 1), tab.promises.items.len);
    try testing.expectEqual(@as(usize, 2), tab.init.items.len);
    try testing.expectEqual(@as(u32, 3), tab.particle_count());
    try testing.expectEqual(FormKind.eventually, tab.form_kinds.items[0]);
    var empty = try normalize_temporal(gpa, &pool, &.{}, &.{});
    defer empty.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), empty.branch_count());
}

test "check: stuttering violation of <>Q without fairness" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const q = try pool.add_atom(gpa, .state_pred, 0);
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{try pool.eventually(gpa, q)});
    defer norm.deinit(gpa);
    var graph = try test_graph(gpa, 2, &.{0}, &.{.{ .src = 0, .dst = 1, .act = 0 }});
    defer graph.deinit(gpa);
    const model: TestModel = .{ .state_truth = &.{0b10}, .enabled_truth = &.{}, .angle_act = &.{} };
    var cx = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, model.evaluator()));
    defer cx.deinit(gpa);
    try testing.expectEqualSlices(u32, &.{0}, cx.states);
    try testing.expectEqual(@as(i64, -1), cx.loop_to);
}

test "check: P ~> Q holds under WF and fails by stuttering without it" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const q = try pool.add_atom(gpa, .state_pred, 1);
    const en = try pool.add_atom(gpa, .enabled_angle, 0);
    const wf = try pool.weak_fair(gpa, en, try pool.add_atom(gpa, .action_pred, 0));
    const lt = try pool.leads_to(gpa, p, q);
    var graph = try test_graph(gpa, 2, &.{0}, &.{.{ .src = 0, .dst = 1, .act = 0 }});
    defer graph.deinit(gpa);
    const model: TestModel = .{
        .state_truth = &.{ 0b01, 0b10 },
        .enabled_truth = &.{0b01},
        .angle_act = &.{0},
    };
    const ev = model.evaluator();
    var fair = try normalize_temporal(gpa, &pool, &.{wf}, &.{lt});
    defer fair.deinit(gpa);
    try testing.expect(try check_liveness(gpa, &pool, &fair, &graph, ev) == .satisfied);
    var unfair = try normalize_temporal(gpa, &pool, &.{}, &.{lt});
    defer unfair.deinit(gpa);
    var cx = try expect_violation(try check_liveness(gpa, &pool, &unfair, &graph, ev));
    defer cx.deinit(gpa);
    try testing.expectEqualSlices(u32, &.{0}, cx.states);
    try testing.expectEqual(@as(i64, -1), cx.loop_to);
}

/// States 0, 1, 2 (x = 1 only in state 1). A: 0 -> 1 (enabled in 0). B: 0 -> 2 -> 0.
/// The cycle 0 -> 2 -> 0 is weakly fair to A (A is disabled in 2) but not strongly fair.
fn sf_wf_fixture(gpa: std.mem.Allocator) !types.CsrGraph {
    const graph = try test_graph(gpa, 3, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 0, .dst = 2, .act = 1 },
        .{ .src = 2, .dst = 0, .act = 1 },
    });
    assert(graph.state_count == 3);
    assert(graph.edges.len == 3);
    return graph;
}

const sf_wf_model: TestModel = .{
    .state_truth = &.{0b010},
    .enabled_truth = &.{ 0b001, 0b101 },
    .angle_act = &.{ 0, 1 },
};

test "check: SF passes where WF leaves a fair lasso violation" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const x1 = try pool.add_atom(gpa, .state_pred, 0);
    const en_a = try pool.add_atom(gpa, .enabled_angle, 0);
    const en_b = try pool.add_atom(gpa, .enabled_angle, 1);
    const ang_a = try pool.add_atom(gpa, .action_pred, 0);
    const ang_b = try pool.add_atom(gpa, .action_pred, 1);
    const wf_b = try pool.weak_fair(gpa, en_b, ang_b);
    const prop = try pool.always(gpa, try pool.eventually(gpa, x1));
    var graph = try sf_wf_fixture(gpa);
    defer graph.deinit(gpa);
    const ev = sf_wf_model.evaluator();

    const sf_a = try pool.strong_fair(gpa, en_a, ang_a);
    var strong = try normalize_temporal(gpa, &pool, &.{ sf_a, wf_b }, &.{prop});
    defer strong.deinit(gpa);
    try testing.expect(try check_liveness(gpa, &pool, &strong, &graph, ev) == .satisfied);

    const wf_a = try pool.weak_fair(gpa, en_a, ang_a);
    var weak = try normalize_temporal(gpa, &pool, &.{ wf_a, wf_b }, &.{prop});
    defer weak.deinit(gpa);
    var cx = try expect_violation(try check_liveness(gpa, &pool, &weak, &graph, ev));
    defer cx.deinit(gpa);
    // A valid lasso alternates 0 and 2 via B and never visits state 1 (x = 1).
    try testing.expect(cx.states.len >= 3);
    for (cx.states, 0..) |s, i| try testing.expectEqual(@as(u32, if (i % 2 == 0) 0 else 2), s);
    try testing.expectEqual(@as(i32, -1), cx.actions[0]);
    for (cx.actions[1..]) |a| try testing.expectEqual(@as(i32, 1), a);
    try testing.expectEqual(@as(i64, 1), cx.loop_to);
    try testing.expectEqual(@as(i32, 1), cx.loop_action);
}

test "check: WF on B alone lets the 0-2 cycle violate []<>x" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const x1 = try pool.add_atom(gpa, .state_pred, 0);
    const en_b = try pool.add_atom(gpa, .enabled_angle, 1);
    const ang_b = try pool.add_atom(gpa, .action_pred, 1);
    const prop = try pool.always(gpa, try pool.eventually(gpa, x1));
    var graph = try sf_wf_fixture(gpa);
    defer graph.deinit(gpa);
    const wf_b = try pool.weak_fair(gpa, en_b, ang_b);
    var norm = try normalize_temporal(gpa, &pool, &.{wf_b}, &.{prop});
    defer norm.deinit(gpa);
    const ev = sf_wf_model.evaluator();
    var cx = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, ev));
    defer cx.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), cx.states[0]);
    try testing.expect(cx.loop_to >= 0);
    for (cx.states) |s| try testing.expect(s != 1);
}

test "check: action atom in state position fails loudly" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    var graph = try test_graph(gpa, 1, &.{0}, &.{});
    defer graph.deinit(gpa);
    const model: TestModel = .{ .state_truth = &.{}, .enabled_truth = &.{}, .angle_act = &.{0} };
    _ = try pool.add_atom(gpa, .action_pred, 0);
    var live = try LiveGraph.build(gpa, &graph);
    defer live.deinit(gpa);
    var chk = try Checker.init(gpa, &pool, &graph, &live, model.evaluator());
    defer chk.deinit();
    const act = try pool.atom(gpa, 0, level_action);
    try testing.expectError(error.ActionInStatePosition, chk.eval_pred(act, 0, null));
    try testing.expectEqual(false, try chk.eval_pred(act, 0, 0));
    try testing.expectEqual(@as(u32, 1), chk.live.edge_count());
    try testing.expectEqual(@as(i32, -1), chk.live.edge_act[0]);
}

test "liveness 2-bit packed state and edge caches pack 4 entries per byte across boundaries" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const s_atom = try pool.add_atom(gpa, .state_pred, 0);
    const e_atom = try pool.add_atom(gpa, .action_pred, 0);
    _ = s_atom;
    _ = e_atom;
    var edges: [13]TestEdge = undefined;
    for (&edges, 0..) |*e, i| {
        e.* = .{ .src = @intCast(i), .dst = @intCast((i + 1) % 13), .act = @intCast(i & 1) };
    }
    var graph = try test_graph(gpa, 13, &.{0}, &edges);
    defer graph.deinit(gpa);
    const model: TestModel = .{
        .state_truth = &.{0b1_0110_1001_0101},
        .enabled_truth = &.{},
        .angle_act = &.{1},
    };
    var live = try LiveGraph.build(gpa, &graph);
    defer live.deinit(gpa);
    var chk = try Checker.init(gpa, &pool, &graph, &live, model.evaluator());
    defer chk.deinit();
    for (0..13) |s| {
        const exp = ((model.state_truth[0] >> @intCast(s)) & 1) != 0;
        try testing.expectEqual(exp, try chk.eval_atom(0, @intCast(s), null));
        try testing.expectEqual(exp, try chk.eval_atom(0, @intCast(s), null));
        const e0 = chk.live.edge_start[s];
        const act_exp = chk.live.edge_act[e0] == 1;
        try testing.expectEqual(act_exp, try chk.eval_atom(1, @intCast(s), e0));
        try testing.expectEqual(act_exp, try chk.eval_atom(1, @intCast(s), e0));
    }
    try testing.expectEqual(@as(usize, 4), chk.state_cache[0].items.len);
    try testing.expectEqual(
        (@as(usize, chk.live.edge_count()) + 3) / 4,
        chk.edge_cache[1].items.len,
    );
}

test "wave18: Streett SCC pruning finds fair sub-SCC lasso across multi-SF pairs without 2^k DNF" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    // Single SCC {0, 1, 2, 3}: 0 <-> 1 (act 0), 1 <-> 2 (act 1), 2 <-> 3 (act 2).
    // Action 3 (never taken) is enabled at state 0 only; action 4 (never taken) at state 1 only.
    // Property []<>goal (goal holds nowhere). Pruning removes state 0 (SF_3), then state 1 (SF_4),
    // leaving fair sub-SCC {2, 3} with cycle 2 <-> 3 (act 2)!
    var graph = try test_graph(gpa, 4, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 1, .dst = 0, .act = 0 },
        .{ .src = 1, .dst = 2, .act = 1 },
        .{ .src = 2, .dst = 1, .act = 1 },
        .{ .src = 2, .dst = 3, .act = 2 },
        .{ .src = 3, .dst = 2, .act = 2 },
    });
    defer graph.deinit(gpa);
    const goal = try pool.add_atom(gpa, .state_pred, 0);
    const en3 = try pool.add_atom(gpa, .enabled_angle, 0);
    const en4 = try pool.add_atom(gpa, .enabled_angle, 1);
    const act3 = try pool.add_atom(gpa, .action_pred, 0);
    const act4 = try pool.add_atom(gpa, .action_pred, 1);
    const act2 = try pool.add_atom(gpa, .action_pred, 2);
    const sf3 = try pool.strong_fair(gpa, en3, act3);
    const sf4 = try pool.strong_fair(gpa, en4, act4);
    const act_ea_pair = try pool.disj2(
        gpa,
        try pool.eventually(gpa, try pool.always(gpa, act2)),
        try pool.always(gpa, try pool.eventually(gpa, act3)),
    );
    const prop = try pool.always(gpa, try pool.eventually(gpa, goal));
    var norm = try normalize_temporal(gpa, &pool, &.{ sf3, sf4, act_ea_pair }, &.{prop});
    defer norm.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), norm.pems.items.len);
    try testing.expectEqual(@as(u32, 3), norm.pems.items[0].streett.len);
    const model: TestModel = .{
        .state_truth = &.{0b0000},
        .enabled_truth = &.{ 0b0001, 0b0010 },
        .angle_act = &.{ 3, 4, 2 },
    };
    var cx = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, model.evaluator()));
    defer cx.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), cx.states[0]);
    try testing.expect(cx.loop_to >= 0);
    try testing.expectEqual(@as(i32, 2), cx.loop_action);
}

test "wave30: 2-particle transient-init live_view matches full lasso prefix when s0 != t0" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    // Negated `a0 => <>a1` is `a0 /\ []~a1`: 2-particle transient-init tableau `p0 -> p1 -> p1`.
    const a0 = try pool.add_atom(gpa, .state_pred, 0);
    const a1 = try pool.add_atom(gpa, .state_pred, 1);
    const prop = try pool.implies(gpa, a0, try pool.eventually(gpa, a1));
    var graph = try test_graph(gpa, 2, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 1, .dst = 1, .act = 1 },
    });
    defer graph.deinit(gpa);
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{prop});
    defer norm.deinit(gpa);
    const model: TestModel = .{
        .state_truth = &.{ 0b01, 0b00 },
        .enabled_truth = &.{},
        .angle_act = &.{},
    };
    var cx = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, model.evaluator()));
    defer cx.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), cx.states[0]);
}

test "wave30: sparse tableau product (>8 particles) and precomputed state_bits" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    // 2 states: 0 -> 1, 1 -> 1. Disjunction of 4 leads-to negates to 4 promises -> > 8 particles.
    var graph = try test_graph(gpa, 2, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 1, .dst = 1, .act = 0 },
    });
    defer graph.deinit(gpa);
    var props: [4]TempId = undefined;
    for (0..4) |i| {
        const p = try pool.add_atom(gpa, .state_pred, @intCast(i * 2));
        const q = try pool.add_atom(gpa, .state_pred, @intCast(i * 2 + 1));
        props[i] = try pool.leads_to(gpa, p, q);
    }
    const disj = try pool.junction(gpa, false, &props);
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{disj});
    defer norm.deinit(gpa);
    try testing.expect(norm.groups.items[0].tableau.particle_count() > 8);
    // Case A: P0..P3 and Q3 hold at state 1 -> satisfied via precomputed state_bits (even with
    // state_truth all-zero, proving the bitset fast path is actually used).
    var bits: [8][1]u64 = undefined;
    var slices: [8][]const u64 = undefined;
    for (0..4) |i| {
        bits[i * 2] = .{0b10};
        bits[i * 2 + 1] = .{0b00};
        slices[i * 2] = &bits[i * 2];
        slices[i * 2 + 1] = &bits[i * 2 + 1];
    }
    bits[7] = .{0b10};
    const truth: [8]u32 = @splat(0);
    const model: TestModel = .{ .state_truth = &truth, .enabled_truth = &.{}, .angle_act = &.{} };
    var ev = model.evaluator();
    ev.state_bits = &slices;
    const res_ok = try check_liveness(gpa, &pool, &norm, &graph, ev);
    try testing.expect(res_ok == .satisfied);
    // Case B: Q3 cleared -> 0 -> 1 -> 1... violates all 4 leads-to; tests lazy BFS prev path.
    bits[7] = .{0b00};
    var cx = try expect_violation(try check_liveness(gpa, &pool, &norm, &graph, ev));
    defer cx.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), cx.states[0]);
    try testing.expectEqual(@as(usize, 2), cx.states.len);
    try testing.expectEqual(@as(u32, 1), cx.states[1]);
}

const QuotientSelfLoopModel = struct {
    state_truth: []const u32,
    enabled_truth: []const u32,
    angle_act: []const i32,

    fn evaluator(self: *const QuotientSelfLoopModel) GraphEvaluator {
        assert(self.enabled_truth.len <= 16);
        assert(self.angle_act.len <= 16);
        return .{
            .ctx = self,
            .state_atom_fn = state_atom,
            .action_atom_fn = action_atom,
            .enabled_angle_fn = enabled_angle,
        };
    }

    fn state_atom(ctx: *const anyopaque, state_idx: u32, atom_id: u32) EvalError!bool {
        const self: *const QuotientSelfLoopModel = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.state_truth.len);
        assert(state_idx < 32);
        return (self.state_truth[atom_id] >> @intCast(state_idx)) & 1 == 1;
    }

    fn enabled_angle(ctx: *const anyopaque, state_idx: u32, atom_id: u32) EvalError!bool {
        const self: *const QuotientSelfLoopModel = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.enabled_truth.len);
        assert(state_idx < 32);
        return (self.enabled_truth[atom_id] >> @intCast(state_idx)) & 1 == 1;
    }

    fn action_atom(
        ctx: *const anyopaque,
        src: u32,
        _: u32,
        act_id: i32,
        _: u32,
        atom_id: u32,
    ) EvalError!bool {
        const self: *const QuotientSelfLoopModel = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.angle_act.len);
        assert(src < 32);
        return act_id == self.angle_act[atom_id];
    }
};

test "fairness cache and precomputed bits do not alias state_pred with enabled_angle on ext_id" {
    const gpa = testing.allocator;
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);

    // State atom P and ENABLED atom both share ext_id == 0!
    // P is TRUE only at state 1; ENABLED(A) is TRUE at state 0; A transitions 0 -> 1.
    // Property `<>P` holds iff ENABLED(A) is recognized as TRUE (not aliased onto P=FALSE).
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const en_a = try pool.add_atom(gpa, .enabled_angle, 0);
    const act_a = try pool.add_atom(gpa, .action_pred, 0);
    const wf_a = try pool.weak_fair(gpa, en_a, act_a);
    const prop = try pool.eventually(gpa, p);

    var graph = try test_graph(gpa, 2, &.{0}, &.{.{ .src = 0, .dst = 1, .act = 0 }});
    defer graph.deinit(gpa);

    const state_bit0 = [_]u64{0b10};
    const state_slices = [_][]const u64{&state_bit0};
    const model: TestModel = .{
        .state_truth = &.{0b00},
        .enabled_truth = &.{0b01},
        .angle_act = &.{0},
    };
    var ev = model.evaluator();
    ev.state_bits = &state_slices;

    var norm = try normalize_temporal(gpa, &pool, &.{wf_a}, &.{prop});
    defer norm.deinit(gpa);
    try testing.expect(try check_liveness(gpa, &pool, &norm, &graph, ev) == .satisfied);

    // Now test explicit enabled_bits overriding enabled_truth independently of state_bits[0].
    const en_bit0 = [_]u64{0b01};
    const en_slices = [_][]const u64{&en_bit0};
    const model_en_bits: TestModel = .{
        .state_truth = &.{0b00},
        .enabled_truth = &.{0b00},
        .angle_act = &.{0},
    };
    var ev2 = model_en_bits.evaluator();
    ev2.state_bits = &state_slices;
    ev2.enabled_bits = &en_slices;
    try testing.expect(try check_liveness(gpa, &pool, &norm, &graph, ev2) == .satisfied);
}

test "symmetry quotient self-loops under WF preserve alternating steps without stuttering" {
    const gpa = testing.allocator;
    for ([_]bool{ false, true }) |with_sym_rows| {
        var pool = try TempExprPool.init(gpa);
        defer pool.deinit(gpa);

        // Two interchangeable processes step on the single quotient representative state 0:
        // act 0 (P1) and act 1 (P2), both self-loops 0 -> 0. Both have WF(<Pi>_v).
        // Under []<>goal with goal FALSE at 0, the fair alternating lasso 0 -> 0 -> 0
        // violates []<>goal and must project as a real cycle (loop_to >= 0), not stuttering.
        const goal = try pool.add_atom(gpa, .state_pred, 0);
        const en1 = try pool.add_atom(gpa, .enabled_angle, 0);
        const en2 = try pool.add_atom(gpa, .enabled_angle, 1);
        const a1 = try pool.add_atom(gpa, .action_pred, 0);
        const a2 = try pool.add_atom(gpa, .action_pred, 1);
        const wf1 = try pool.weak_fair(gpa, en1, a1);
        const wf2 = try pool.weak_fair(gpa, en2, a2);
        const prop = try pool.always(gpa, try pool.eventually(gpa, goal));

        var graph = try test_graph(gpa, 1, &.{0}, &.{
            .{ .src = 0, .dst = 0, .act = 0 },
            .{ .src = 0, .dst = 0, .act = 1 },
        });
        defer graph.deinit(gpa);
        if (with_sym_rows) {
            const sym = try gpa.alloc(u32, 2);
            sym[0] = 0;
            sym[1] = 1;
            graph.sym_succ_rows = sym;
        }

        const qm: QuotientSelfLoopModel = .{
            .state_truth = &.{0b0},
            .enabled_truth = &.{ 0b1, 0b1 },
            .angle_act = &.{ 0, 1 },
        };
        var norm = try normalize_temporal(gpa, &pool, &.{ wf1, wf2 }, &.{prop});
        defer norm.deinit(gpa);

        var cx = try expect_violation(
            try check_liveness(gpa, &pool, &norm, &graph, qm.evaluator()),
        );
        defer cx.deinit(gpa);
        try testing.expect(cx.loop_to >= 0);
        const ls: usize = @intCast(cx.loop_to);
        try testing.expect(ls < cx.states.len);
        var saw_a0 = cx.loop_action == 0;
        var saw_a1 = cx.loop_action == 1;
        for (cx.actions[ls + 1 ..]) |a| {
            if (a == 0) saw_a0 = true;
            if (a == 1) saw_a1 = true;
        }
        try testing.expect(saw_a0 and saw_a1);
    }

    // Explicit same-state non-distinguishable self-loop without sym_succ_rows still stutters.
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const goal = try pool.add_atom(gpa, .state_pred, 0);
    const prop = try pool.eventually(gpa, goal);
    var graph = try test_graph(gpa, 1, &.{0}, &.{.{ .src = 0, .dst = 0, .act = 2 }});
    defer graph.deinit(gpa);
    const model: TestModel = .{ .state_truth = &.{0b0}, .enabled_truth = &.{}, .angle_act = &.{} };
    var norm = try normalize_temporal(gpa, &pool, &.{}, &.{prop});
    defer norm.deinit(gpa);
    var cx = try expect_violation(
        try check_liveness(gpa, &pool, &norm, &graph, model.evaluator()),
    );
    defer cx.deinit(gpa);
    try testing.expectEqual(@as(i64, -1), cx.loop_to);
}

test "track2: LiveGraph O(1) edge dedup preserves distinct actions and drops exact duplicates" {
    const gpa = testing.allocator;
    // State 0 has duplicate (0->1, act=0), multiple distinct actions to 1 (acts 0, 1, 2, 3)
    // interleaved with duplicates, plus edge (0->2, act=0) duplicated.
    var graph = try test_graph(gpa, 3, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 0, .dst = 1, .act = 1 },
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 0, .dst = 1, .act = 2 },
        .{ .src = 0, .dst = 1, .act = 1 },
        .{ .src = 0, .dst = 1, .act = 3 },
        .{ .src = 0, .dst = 1, .act = 2 },
        .{ .src = 0, .dst = 2, .act = 0 },
        .{ .src = 0, .dst = 2, .act = 0 },
        .{ .src = 1, .dst = 2, .act = 0 },
        .{ .src = 2, .dst = 0, .act = 0 },
    });
    defer graph.deinit(gpa);

    var live = try LiveGraph.build(gpa, &graph);
    defer live.deinit(gpa);
    // State 0: 4 distinct actions to 1 + 1 to 2 + 1 stutter self-loop = 6 edges.
    try testing.expectEqual(@as(u32, 6), live.edge_start[1] - live.edge_start[0]);
    try testing.expectEqualSlices(u32, &.{ 1, 1, 1, 1, 2, 0 }, live.edge_to[0..6]);
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 0, -1 }, live.edge_act[0..6]);
    // States 1 and 2 have degree 1 + stutter = 2 edges each.
    try testing.expectEqual(@as(u32, 2), live.edge_start[2] - live.edge_start[1]);
    try testing.expectEqual(@as(u32, 2), live.edge_start[3] - live.edge_start[2]);
}

test "track2: SCC witness-mask aggregation matches multi-WF and multi-SF semantics" {
    const gpa = testing.allocator;
    // 4-state cycle 0 -> 1 -> 2 -> 3 -> 0 with 4 distinct actions (acts 0..3) and a shortcut
    // 0 -> 2 (act 4) creating an unfair sub-SCC {0, 2, 3} that omits act 0 & act 1.
    // Under WF(act 0..2) + SF(act 3) and property []<>(state 1):
    // - Full SCC {0,1,2,3} visits state 1 (so []<>s1 holds there).
    // - With []<>(~s1), sub-SCC {0,2,3} has act 0 enabled at 0 (not taken), so WF(act 0) rejects it
    //   and property <>s1 holds!
    var pool = try TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const s1 = try pool.add_atom(gpa, .state_pred, 0);
    const s3 = try pool.add_atom(gpa, .state_pred, 1);
    const en0 = try pool.add_atom(gpa, .enabled_angle, 0);
    const en1 = try pool.add_atom(gpa, .enabled_angle, 1);
    const en2 = try pool.add_atom(gpa, .enabled_angle, 2);
    const en3 = try pool.add_atom(gpa, .enabled_angle, 3);
    const a0 = try pool.add_atom(gpa, .action_pred, 0);
    const a1 = try pool.add_atom(gpa, .action_pred, 1);
    const a2 = try pool.add_atom(gpa, .action_pred, 2);
    const a3 = try pool.add_atom(gpa, .action_pred, 3);
    const wf0 = try pool.weak_fair(gpa, en0, a0);
    const wf1 = try pool.weak_fair(gpa, en1, a1);
    const sf2 = try pool.strong_fair(gpa, en2, a2);
    const sf3 = try pool.strong_fair(gpa, en3, a3);

    var graph = try test_graph(gpa, 4, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 0 },
        .{ .src = 1, .dst = 2, .act = 1 },
        .{ .src = 2, .dst = 3, .act = 2 },
        .{ .src = 3, .dst = 0, .act = 3 },
        .{ .src = 0, .dst = 2, .act = 4 },
        .{ .src = 0, .dst = 0, .act = 5 },
    });
    defer graph.deinit(gpa);

    const model: TestModel = .{
        .state_truth = &.{ 0b0010, 0b1000 },
        .enabled_truth = &.{ 0b0001, 0b0010, 0b0100, 0b1000 },
        .angle_act = &.{ 0, 1, 2, 3 },
    };

    // Case 1: Under SF(a0) + WF(a1) + SF(a2) + SF(a3), []<>(s1) AND []<>(s3) BOTH hold.
    const sf0 = try pool.strong_fair(gpa, en0, a0);
    const prop_ok = try pool.conj2(
        gpa,
        try pool.always(gpa, try pool.eventually(gpa, s1)),
        try pool.always(gpa, try pool.eventually(gpa, s3)),
    );
    var norm_ok = try normalize_temporal(gpa, &pool, &.{ sf0, wf1, sf2, sf3 }, &.{prop_ok});
    defer norm_ok.deinit(gpa);
    try testing.expect(
        try check_liveness(gpa, &pool, &norm_ok, &graph, model.evaluator()) == .satisfied,
    );

    // Case 2: Under WF(a0) (weak, NOT strong!), the cycle 0 -> 2 -> 3 -> 0 disables a0 at 2,3
    // and never visits state 1, so []<>(s1) is VIOLATED via a valid lasso over {0, 2, 3}!
    const prop_bad = try pool.always(gpa, try pool.eventually(gpa, s1));
    var norm_bad = try normalize_temporal(gpa, &pool, &.{ wf0, wf1, sf2, sf3 }, &.{prop_bad});
    defer norm_bad.deinit(gpa);
    var cx = try expect_violation(
        try check_liveness(gpa, &pool, &norm_bad, &graph, model.evaluator()),
    );
    defer cx.deinit(gpa);
    try testing.expect(cx.loop_to >= 0);
    for (cx.states) |st| try testing.expect(st != 1);
}
