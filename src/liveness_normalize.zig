//! Liveness normalization: PEM / Streett pair extraction and the `Normalized` result
//! that `normalize_temporal` builds from a temporal formula.

const std = @import("std");
const assert = std.debug.assert;
const mem_util = @import("mem_util.zig");

const liveness_dnf = @import("liveness_dnf.zig");
const liveness_pool = @import("liveness_pool.zig");
const liveness_tableau = @import("liveness_tableau.zig");

const TempId = liveness_pool.TempId;
const invalid_id = liveness_pool.invalid_id;
const level_state = liveness_pool.level_state;
const level_action = liveness_pool.level_action;
const level_temporal = liveness_pool.level_temporal;
const steps_max = liveness_pool.steps_max;
const particles_max = liveness_pool.particles_max;
const Error = liveness_pool.Error;
const Range = liveness_pool.Range;
const TempNode = liveness_pool.TempNode;
const TempExprPool = liveness_pool.TempExprPool;
const aliases = liveness_pool.aliases;
const Rewriter = liveness_dnf.Rewriter;
const Dnf = liveness_dnf.Dnf;
const has_action = liveness_tableau.has_action;
const build_tableau = liveness_tableau.build_tableau;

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
        mem_util.deinit_fields(self, gpa);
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

    pub fn kids_of_form(self: *const Tableau, form: u32) []const u32 {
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
        mem_util.deinit_fields(self, gpa);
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
pub fn streett_pair(pool: *const TempExprPool, c: TempId) ?StreettPair {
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

pub fn expr_matches(
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    root: TempId,
    comptime pred: fn (TempNode) bool,
) Error!bool {
    assert(root < pool.nodes.items.len);
    assert(pool.atoms.items.len <= pool.nodes.items.len);
    var stack: std.ArrayList(TempId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, root);
    var steps: u32 = 0;
    while (stack.pop()) |x| : (steps += 1) {
        if (steps >= steps_max) return error.StepLimitExceeded;
        const n = pool.node(x);
        if (pred(n)) return true;
        switch (n.kind) {
            .not_op, .always, .eventually => try stack.append(gpa, n.a),
            .and_op, .or_op => try stack.appendSlice(gpa, pool.kids_of(x)),
            .atom, .bool_const => {},
        }
    }
    assert(stack.items.len == 0);
    return false;
}
