//! Liveness core: limits, error sets, temporal node types and the hash-consed
//! `TempExprPool` shared by every `liveness_*` module.

const std = @import("std");
const assert = std.debug.assert;
const mem_util = @import("mem_util.zig");
const types = @import("types.zig");

pub const TempId = u32;

pub const invalid_id: u32 = types.invalid_id;

pub const level_constant: u8 = 0;

pub const level_state: u8 = 1;

pub const level_action: u8 = 2;

pub const level_temporal: u8 = 3;

pub const steps_max: u32 = 1 << 26;

pub const dnf_clauses_max: u32 = 100_000;

pub const particles_max: u32 = 20_000;

pub const arena_max: u32 = 1 << 28;

const buckets_initial: u32 = 256;

pub const unvisited: i64 = -2;

pub const path_root: i64 = -1;

comptime {
    assert(level_constant < level_state);
    assert(level_state < level_action);
    assert(level_action < level_temporal);
    assert(std.math.isPowerOfTwo(buckets_initial));
    assert(dnf_clauses_max < steps_max);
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
    from_fairness: bool = false,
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
        mem_util.deinit_fields(self, gpa);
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

    /// `<<A>>_v` == `v' # v /\ A`; `unchanged` is the action atom for `v' = v`.
    pub fn angle_action(
        self: *TempExprPool,
        gpa: std.mem.Allocator,
        act: TempId,
        unchanged: TempId,
    ) Error!TempId {
        assert(self.level(act) <= level_action);
        assert(self.level(unchanged) <= level_action);
        return self.conj2(gpa, try self.negate(gpa, unchanged), act);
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

pub fn aliases(buffer: []const TempId, items: []const TempId) bool {
    assert(buffer.len < invalid_id);
    assert(items.len < invalid_id);
    if (buffer.len == 0 or items.len == 0) return false;
    const b_lo = @intFromPtr(buffer.ptr);
    const b_hi = b_lo + buffer.len * @sizeOf(TempId);
    const i_lo = @intFromPtr(items.ptr);
    return i_lo >= b_lo and i_lo < b_hi;
}
