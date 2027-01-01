//! Boolean clause store, heap, and Tseitin gate builders for the CDCL(T) solver.

const std = @import("std");
const assert = std.debug.assert;
const smt = @import("smt.zig");
const types = @import("smt_types.zig");

const Solver = smt.Solver;
const BoolVar = types.BoolVar;
const Lit = types.Lit;
const Error = types.Error;
const lit_true = types.lit_true;
const lit_false = types.lit_false;
const no_clause = types.no_clause;
const invalid_u32 = types.invalid_u32;
const pos = types.pos;
const neg = types.neg;
const var_of = types.var_of;
const is_neg = types.is_neg;
const TseitinBinKey = types.TseitinBinKey;
const TseitinIteKey = types.TseitinIteKey;

pub fn heap_less(self: *const Solver, a: BoolVar, b: BoolVar) bool {
    assert(a < self.activity.items.len);
    assert(b < self.activity.items.len);
    const aa = self.activity.items[a];
    const ab = self.activity.items[b];
    if (aa != ab) return aa > ab;
    return a < b;
}

pub fn heap_sift_up(self: *Solver, pos_in: u32) void {
    assert(pos_in < self.heap.items.len);
    var idx = pos_in;
    const v = self.heap.items[idx];
    var guard: u32 = 0;
    while (idx > 0) : (guard += 1) {
        assert(guard < 64);
        const parent = (idx - 1) >> 1;
        const pv = self.heap.items[parent];
        if (!self.heap_less(v, pv)) break;
        self.heap.items[idx] = pv;
        self.heap_pos.items[pv] = idx;
        idx = parent;
    }
    self.heap.items[idx] = v;
    self.heap_pos.items[v] = idx;
}

pub fn heap_sift_down(self: *Solver, pos_in: u32) void {
    assert(pos_in < self.heap.items.len);
    const n: u32 = @intCast(self.heap.items.len);
    var idx = pos_in;
    const v = self.heap.items[idx];
    var guard: u32 = 0;
    while (true) : (guard += 1) {
        assert(guard < 64);
        const left = (idx << 1) + 1;
        if (left >= n) break;
        const right = left + 1;
        const pick_right = right < n and
            self.heap_less(self.heap.items[right], self.heap.items[left]);
        const best = if (pick_right) right else left;
        if (!self.heap_less(self.heap.items[best], v)) break;
        const bv = self.heap.items[best];
        self.heap.items[idx] = bv;
        self.heap_pos.items[bv] = idx;
        idx = best;
    }
    self.heap.items[idx] = v;
    self.heap_pos.items[v] = idx;
}

pub fn heap_insert(self: *Solver, v: BoolVar) Error!void {
    assert(v < self.heap_pos.items.len);
    if (self.heap_pos.items[v] != invalid_u32) return;
    const idx: u32 = @intCast(self.heap.items.len);
    try self.heap.append(self.gpa, v);
    self.heap_pos.items[v] = idx;
    self.heap_sift_up(idx);
    assert(self.heap_pos.items[v] < self.heap.items.len);
}

pub fn heap_pop(self: *Solver) ?BoolVar {
    assert(self.heap.items.len <= self.vals.items.len);
    if (self.heap.items.len == 0) return null;
    const top = self.heap.items[0];
    self.heap_pos.items[top] = invalid_u32;
    const last = self.heap.pop().?;
    if (self.heap.items.len > 0) {
        self.heap.items[0] = last;
        self.heap_pos.items[last] = 0;
        self.heap_sift_down(0);
    }
    assert(self.heap_pos.items[top] == invalid_u32);
    return top;
}

pub fn bump_var_activity(self: *Solver, v: BoolVar) void {
    assert(v < self.activity.items.len);
    if (v == 0) return;
    self.activity.items[v] += self.var_inc;
    if (self.activity.items[v] > 1e100) {
        for (self.activity.items) |*a| a.* *= 1e-100;
        self.var_inc *= 1e-100;
    }
    const hp = self.heap_pos.items[v];
    if (hp != invalid_u32) self.heap_sift_up(hp);
    assert(self.var_inc > 0.0);
}

// ---------------------------------------------------------------- clauses & Tseitin

pub fn push(self: *Solver) Error!void {
    assert(self.trail_lim.items.len == 0);
    const act = try self.new_bool();
    try self.scope_acts.append(self.gpa, act);
    assert(self.scope_acts.items.len >= 1);
}

pub fn pop(self: *Solver) Error!void {
    assert(self.scope_acts.items.len > 0);
    assert(self.trail_lim.items.len == 0);
    const act = self.scope_acts.pop().?;
    try self.add_clause_raw(&.{neg(act)}, false, 0);
}

pub fn assert_lit(self: *Solver, lit: Lit) Error!void {
    assert(var_of(lit) < self.vals.items.len);
    assert(self.trail_lim.items.len == 0);
    return self.add_clause(&.{lit});
}

pub fn add_clause(self: *Solver, lits: []const Lit) Error!void {
    assert(self.trail_lim.items.len == 0);
    assert(lits.len < (1 << 24));
    if (self.scope_acts.items.len == 0) {
        return self.add_clause_raw(lits, false, 0);
    }
    self.clause_scratch.clearRetainingCapacity();
    try self.clause_scratch.ensureTotalCapacity(self.gpa, lits.len + 1);
    self.clause_scratch.appendSliceAssumeCapacity(lits);
    const act = self.scope_acts.items[self.scope_acts.items.len - 1];
    self.clause_scratch.appendAssumeCapacity(neg(act));
    return self.add_clause_raw(self.clause_scratch.items, false, 0);
}

pub fn add_clause_raw(self: *Solver, lits: []const Lit, learned: bool, lbd: u16) Error!void {
    assert(learned or self.trail_lim.items.len == 0);
    assert(lits.len < (1 << 24));
    if (self.unsat_level0 and !learned) return;
    if (!learned) {
        return self.add_input_clause(lits);
    }
    assert(lits.len >= 2);
    const cid = try self.store_clause(lits, true, lbd);
    try self.attach_clause(cid);
}

pub fn add_input_clause(self: *Solver, raw: []const Lit) Error!void {
    assert(self.trail_lim.items.len == 0);
    var buf: std.ArrayList(Lit) = .empty;
    defer buf.deinit(self.gpa);
    try buf.ensureTotalCapacity(self.gpa, raw.len);
    for (raw) |l| {
        assert(var_of(l) < self.vals.items.len);
        const v = self.lit_val(l);
        if (v == .t) return;
        if (v == .f) continue;
        buf.appendAssumeCapacity(l);
    }
    std.mem.sort(Lit, buf.items, {}, std.sort.asc(Lit));
    var w: usize = 0;
    for (buf.items) |l| {
        if (w > 0 and buf.items[w - 1] == l) continue;
        if (w > 0 and buf.items[w - 1] == neg(l)) return;
        buf.items[w] = l;
        w += 1;
    }
    buf.items.len = w;
    if (w == 0) {
        self.unsat_level0 = true;
        return;
    }
    if (w == 1) {
        if (!try self.enqueue_checked(buf.items[0], no_clause)) {
            self.unsat_level0 = true;
        }
        return;
    }
    const cid = try self.store_clause(buf.items, false, 0);
    try self.attach_clause(cid);
}

pub fn store_clause(self: *Solver, lits: []const Lit, learned: bool, lbd: u16) Error!u32 {
    assert(lits.len >= 2);
    assert(self.clauses.items.len < no_clause);
    const start: u32 = @intCast(self.clause_lits.items.len);
    try self.clause_lits.appendSlice(self.gpa, lits);
    const cid: u32 = @intCast(self.clauses.items.len);
    try self.clauses.append(self.gpa, .{
        .start = start,
        .len = @intCast(lits.len),
        .lbd = lbd,
        .learned = learned,
        .active = true,
    });
    if (learned) self.num_learnts += 1;
    return cid;
}

pub fn attach_clause(self: *Solver, cid: u32) Error!void {
    assert(cid < self.clauses.items.len);
    const cl = self.clauses.items[cid];
    assert(cl.len >= 2);
    const l0 = self.clause_lits.items[cl.start];
    const l1 = self.clause_lits.items[cl.start + 1];
    try self.watches.items[neg(l0)].append(self.gpa, .{ .clause = cid, .blocker = l1 });
    try self.watches.items[neg(l1)].append(self.gpa, .{ .clause = cid, .blocker = l0 });
}

fn hash_lits(lits: []const Lit) u64 {
    assert(lits.len >= 3);
    assert(lits.len < (1 << 24));
    var h: u64 = @as(u64, lits.len) *% 0x9E37_79B9_7F4A_7C15;
    for (lits) |l| {
        h = (h ^ l) *% 0xBF58_476D_1CE4_E5B9;
    }
    return h;
}

const AndCanon = enum { false_v, true_v, single, many };

fn canonicalize_and_lits(self: *Solver, lits: []const Lit) Error!AndCanon {
    assert(lits.len < (1 << 24));
    self.tseitin_scratch.clearRetainingCapacity();
    try self.tseitin_scratch.ensureTotalCapacity(self.gpa, lits.len);
    for (lits) |l| {
        if (l == lit_false) return .false_v;
        if (l != lit_true) self.tseitin_scratch.appendAssumeCapacity(l);
    }
    const items = self.tseitin_scratch.items;
    if (items.len == 0) return .true_v;
    if (items.len == 1) return .single;
    std.mem.sort(Lit, items, {}, std.sort.asc(Lit));
    var w: usize = 0;
    for (items) |l| {
        if (w > 0 and items[w - 1] == l) continue;
        if (w > 0 and items[w - 1] == neg(l)) return .false_v;
        items[w] = l;
        w += 1;
    }
    self.tseitin_scratch.items.len = w;
    assert(w >= 1);
    return if (w == 1) .single else .many;
}

fn lookup_and_nary(self: *const Solver, lits: []const Lit, h: u64) ?Lit {
    assert(lits.len >= 3);
    assert(self.tseitin_nary_defs.items.len <= self.vals.items.len);
    const bucket = self.tseitin_nary_buckets.get(h) orelse return null;
    for (bucket.items) |idx| {
        const def = self.tseitin_nary_defs.items[idx];
        if (def.len != lits.len) continue;
        const slice = self.tseitin_nary_lits.items[def.start..][0..def.len];
        if (std.mem.eql(Lit, slice, lits)) return def.out;
    }
    return null;
}

fn cache_and_nary(self: *Solver, lits: []const Lit, h: u64, out: Lit) Error!void {
    assert(lits.len >= 3);
    assert(self.scope_acts.items.len == 0);
    const start: u32 = @intCast(self.tseitin_nary_lits.items.len);
    try self.tseitin_nary_lits.appendSlice(self.gpa, lits);
    const def_idx: u32 = @intCast(self.tseitin_nary_defs.items.len);
    try self.tseitin_nary_defs.append(self.gpa, .{
        .start = start,
        .len = @intCast(lits.len),
        .out = out,
    });
    const gop = try self.tseitin_nary_buckets.getOrPut(self.gpa, h);
    if (!gop.found_existing) gop.value_ptr.* = .empty;
    try gop.value_ptr.append(self.gpa, def_idx);
}

pub fn mk_and(self: *Solver, lits: []const Lit) Error!Lit {
    assert(lits.len < (1 << 24));
    if (lits.len == 0) return lit_true;
    switch (try canonicalize_and_lits(self, lits)) {
        .false_v => return lit_false,
        .true_v => return lit_true,
        .single => return self.tseitin_scratch.items[0],
        .many => {},
    }
    const canon = self.tseitin_scratch.items;
    const is_global = self.scope_acts.items.len == 0;
    const h: u64 = if (canon.len >= 3) hash_lits(canon) else 0;
    if (canon.len == 2) {
        if (self.tseitin_and2.get(.{ .a = canon[0], .b = canon[1] })) |hit| return hit;
    } else if (lookup_and_nary(self, canon, h)) |hit| {
        return hit;
    }
    const out = try self.new_bool();
    var big: std.ArrayList(Lit) = .empty;
    defer big.deinit(self.gpa);
    try big.ensureTotalCapacity(self.gpa, canon.len + 1);
    big.appendAssumeCapacity(out);
    for (canon) |l| {
        try self.add_clause(&.{ neg(out), l });
        big.appendAssumeCapacity(neg(l));
    }
    try self.add_clause(big.items);
    if (is_global) {
        if (canon.len == 2) {
            try self.tseitin_and2.put(self.gpa, .{ .a = canon[0], .b = canon[1] }, out);
        } else {
            try cache_and_nary(self, canon, h, out);
        }
    }
    assert(out != lit_true);
    return out;
}

pub fn mk_or(self: *Solver, lits: []const Lit) Error!Lit {
    assert(lits.len < (1 << 24));
    if (lits.len == 0) return lit_false;
    var neg_buf: std.ArrayList(Lit) = .empty;
    defer neg_buf.deinit(self.gpa);
    try neg_buf.ensureTotalCapacity(self.gpa, lits.len);
    for (lits) |l| {
        if (l == lit_true) return lit_true;
        if (l != lit_false) neg_buf.appendAssumeCapacity(neg(l));
    }
    if (neg_buf.items.len == 0) return lit_false;
    if (neg_buf.items.len == 1) return neg(neg_buf.items[0]);
    const and_res = try self.mk_and(neg_buf.items);
    const out = neg(and_res);
    assert(var_of(out) < self.vals.items.len);
    return out;
}

pub fn mk_imp(self: *Solver, a: Lit, b: Lit) Error!Lit {
    assert(var_of(a) < self.vals.items.len);
    assert(var_of(b) < self.vals.items.len);
    return self.mk_or(&.{ neg(a), b });
}

pub fn mk_iff(self: *Solver, a: Lit, b: Lit) Error!Lit {
    assert(var_of(a) < self.vals.items.len);
    assert(var_of(b) < self.vals.items.len);
    if (a == b) return lit_true;
    if (a == neg(b)) return lit_false;
    if (a == lit_true) return b;
    if (a == lit_false) return neg(b);
    if (b == lit_true) return a;
    if (b == lit_false) return neg(a);
    const flip = is_neg(a) != is_neg(b);
    const pa = pos(var_of(a));
    const pb = pos(var_of(b));
    const key: TseitinBinKey = if (pa < pb) .{ .a = pa, .b = pb } else .{ .a = pb, .b = pa };
    if (self.tseitin_iff.get(key)) |hit| return if (flip) neg(hit) else hit;
    const out = try self.new_bool();
    try self.add_clause(&.{ neg(out), neg(key.a), key.b });
    try self.add_clause(&.{ neg(out), key.a, neg(key.b) });
    try self.add_clause(&.{ out, key.a, key.b });
    try self.add_clause(&.{ out, neg(key.a), neg(key.b) });
    if (self.scope_acts.items.len == 0) {
        try self.tseitin_iff.put(self.gpa, key, out);
    }
    return if (flip) neg(out) else out;
}

pub fn mk_ite_bool(self: *Solver, cond: Lit, t: Lit, e: Lit) Error!Lit {
    assert(var_of(cond) < self.vals.items.len);
    assert(var_of(t) < self.vals.items.len);
    assert(var_of(e) < self.vals.items.len);
    if (cond == lit_true) return t;
    if (cond == lit_false) return e;
    if (t == e) return t;
    if (t == lit_true and e == lit_false) return cond;
    if (t == lit_false and e == lit_true) return neg(cond);
    if (t == lit_true) return self.mk_or(&.{ cond, e });
    if (t == lit_false) return self.mk_and(&.{ neg(cond), e });
    if (e == lit_true) return self.mk_or(&.{ neg(cond), t });
    if (e == lit_false) return self.mk_and(&.{ cond, t });
    const key: TseitinIteKey = if (is_neg(cond))
        .{ .cond = neg(cond), .t = e, .e = t }
    else
        .{ .cond = cond, .t = t, .e = e };
    if (self.tseitin_ite.get(key)) |hit| return hit;
    const out = try self.new_bool();
    try self.add_clause(&.{ neg(key.cond), neg(key.t), out });
    try self.add_clause(&.{ neg(key.cond), key.t, neg(out) });
    try self.add_clause(&.{ key.cond, neg(key.e), out });
    try self.add_clause(&.{ key.cond, key.e, neg(out) });
    if (self.scope_acts.items.len == 0) {
        try self.tseitin_ite.put(self.gpa, key, out);
    }
    return out;
}
