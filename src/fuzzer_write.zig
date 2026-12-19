//! TLA+ module and cfg text writers for generated fuzzer cases.

const std = @import("std");
const assert = std.debug.assert;
const Random = std.Random;
const Writer = std.Io.Writer;
const fuzzer_plan = @import("fuzzer_plan.zig");

const Buffers = fuzzer_plan.Buffers;
const Case = fuzzer_plan.Case;
const Family = fuzzer_plan.Family;
const Plan = fuzzer_plan.Plan;
const Var = fuzzer_plan.Var;
const derive_expect = fuzzer_plan.derive_expect;
const module_name = fuzzer_plan.module_name;
const packed_bits_max = fuzzer_plan.packed_bits_max;
const plan_liveness = fuzzer_plan.plan_liveness;
const plan_negative = fuzzer_plan.plan_negative;
const plan_small = fuzzer_plan.plan_small;
const plan_wide = fuzzer_plan.plan_wide;
const vars_max = fuzzer_plan.vars_max;

fn pick_family(rng: Random) Family {
    const roll = rng.uintLessThan(u8, 20);
    const family: Family = if (roll < 7) .small else if (roll < 13) .wide else if (roll < 17)
        .liveness
    else
        .negative;
    assert((family == .small) == (roll < 7));
    assert((family == .negative) == (roll >= 17));
    return family;
}

/// Generates the case for `seed`; `family_opt` overrides the family the seed would pick.
pub fn generate(bufs: *Buffers, seed: u64, family_opt: ?Family) Writer.Error!Case {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const picked = pick_family(rng);
    var plan: Plan = .{ .family = family_opt orelse picked };
    switch (plan.family) {
        .small => plan_small(rng, &plan),
        .wide => plan_wide(rng, &plan),
        .liveness => plan_liveness(rng, &plan),
        .negative => plan_negative(rng, &plan),
    }
    plan.expect = derive_expect(&plan);
    var tla: Writer = .fixed(&bufs.tla);
    try write_module(&tla, rng, &plan);
    var cfg: Writer = .fixed(&bufs.cfg);
    try write_cfg(&cfg, &plan);
    assert(tla.end > 0);
    assert(cfg.end > 0);
    assert(plan.bits() <= packed_bits_max);
    return .{
        .seed = seed,
        .family = plan.family,
        .bits = plan.bits(),
        .vars = plan.count,
        .expect = plan.expect,
        .tla = tla.buffered(),
        .cfg = cfg.buffered(),
    };
}

/// An integer as TLA+ needs it inside an expression: negatives in parentheses.
const Int = struct {
    x: i64,

    pub fn format(self: Int, w: *Writer) Writer.Error!void {
        assert(self.x >= std.math.minInt(i32));
        assert(self.x <= std.math.maxInt(i32));
        if (self.x < 0) return w.print("({d})", .{self.x});
        return w.print("{d}", .{self.x});
    }
};

fn int(x: i64) Int {
    assert(x >= std.math.minInt(i32));
    assert(x <= std.math.maxInt(i32));
    return .{ .x = x };
}

fn write_module(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.count <= vars_max);
    try w.print("---- MODULE {s} ----\nEXTENDS Integers, Sequences, FiniteSets\n\n", .{
        module_name,
    });
    try write_var_list(w, plan, "VARIABLES ", "\n");
    try write_var_list(w, plan, "vars == <<", ">>\n\n");
    try write_typeok(w, plan);
    try write_init(w, rng, plan);
    try write_actions(w, rng, plan);
    try write_next(w, plan);
    if (plan.live) try write_spec(w, rng, plan);
    try write_inv(w, rng, plan);
    try write_cons(w, rng, plan);
    if (plan.live) try write_prop(w, rng, plan);
    try w.writeAll("====\n");
}

fn write_var_list(w: *Writer, plan: *const Plan, head: []const u8, tail: []const u8) !void {
    assert(plan.count >= 1);
    assert(head.len > 0);
    assert(tail.len > 0);
    try w.writeAll(head);
    for (0..plan.count) |i| {
        if (i > 0) try w.writeAll(if (i % 16 == 0) ",\n    " else ", ");
        try w.print("v{d}", .{i});
    }
    try w.writeAll(tail);
}

fn write_enum_set(w: *Writer, v: Var) Writer.Error!void {
    assert(v.kind == .enumeration);
    assert(v.lo == 0);
    assert(v.hi >= 1);
    try w.writeAll("{");
    var e: i32 = 0;
    while (e <= v.hi) : (e += 1) {
        if (e > 0) try w.writeAll(", ");
        try w.print("\"e{d}\"", .{e});
    }
    try w.writeAll("}");
}

fn write_domain(w: *Writer, v: Var, i: usize) Writer.Error!void {
    assert(v.lo < v.hi);
    assert(i < vars_max);
    const lo = int(v.lo);
    const hi = int(v.hi);
    switch (v.kind) {
        .boolean => try w.print("v{d} \\in BOOLEAN", .{i}),
        .integer => try w.print("v{d} \\in {f}..{f}", .{ i, lo, hi }),
        .enumeration => {
            try w.print("v{d} \\in ", .{i});
            try write_enum_set(w, v);
        },
        .subset => try w.print("v{d} \\subseteq 1..{d}", .{ i, v.len }),
        .function => try w.print("v{d} \\in [1..{d} -> {f}..{f}]", .{ i, v.len, lo, hi }),
        .sequence => try w.print("v{d} \\in Seq({f}..{f}) /\\ Len(v{d}) <= {d}", .{
            i, lo, hi, i, v.len,
        }),
    }
}

fn write_typeok(w: *Writer, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.bits() <= packed_bits_max);
    try w.writeAll("TypeOK ==\n");
    for (plan.slice(), 0..) |v, i| {
        try w.writeAll("    /\\ ");
        try write_domain(w, v, i);
        try w.writeAll("\n");
    }
    try w.writeAll("\n");
}

/// `spread` allows several initial values; wide specs keep one initial state, since a few dozen
/// two-valued variables would otherwise multiply into billions of initial states.
fn write_init_value(w: *Writer, rng: Random, v: Var, i: usize, spread: bool) Writer.Error!void {
    assert(v.lo < v.hi);
    assert(i < vars_max);
    const cycle = v.mode == .cycle;
    const many = cycle and spread;
    switch (v.kind) {
        .boolean => if (many and rng.boolean()) {
            try w.print("v{d} \\in BOOLEAN", .{i});
        } else {
            try w.print("v{d} = FALSE", .{i});
        },
        .integer => if (many and rng.boolean()) {
            try w.print("v{d} \\in {f}..{f}", .{ i, int(v.lo), int(v.lo + 1) });
        } else if (cycle) {
            try w.print("v{d} = {f}", .{ i, int(rng.intRangeAtMost(i32, v.lo, v.hi)) });
        } else {
            try w.print("v{d} = {f}", .{ i, int(v.lo) });
        },
        .enumeration => try w.print("v{d} = \"e0\"", .{i}),
        .subset => try w.print("v{d} = {{}}", .{i}),
        .function => try w.print("v{d} = [k \\in 1..{d} |-> {f}]", .{ i, v.len, int(v.lo) }),
        .sequence => try w.print("v{d} = <<>>", .{i}),
    }
}

fn write_init(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.budget == 0 or plan.vars[0].mode == .budget);
    try w.writeAll("Init ==\n");
    for (plan.slice(), 0..) |v, i| {
        try w.writeAll("    /\\ ");
        try write_init_value(w, rng, v, i, plan.budget == 0);
        try w.writeAll("\n");
    }
    try w.writeAll("\n");
}

fn write_actions(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.budget >= 0);
    var i = plan.first_action();
    while (i < plan.count) : (i += 1) {
        try w.print("A{d} ==\n", .{i});
        if (plan.budget > 0) try w.print("    /\\ v0 < {d} /\\ v0' = v0 + 1\n", .{plan.budget});
        try w.writeAll("    /\\ ");
        try write_step(w, rng, plan.vars[i], i, plan.budget > 0);
        try w.writeAll("\n");
        try write_unchanged(w, plan, i);
        try w.writeAll("\n");
    }
}

fn write_unchanged(w: *Writer, plan: *const Plan, skip: u32) Writer.Error!void {
    assert(skip < plan.count);
    assert(plan.budget == 0 or skip > 0);
    const first = plan.first_action();
    if (plan.count - first <= 1) return;
    try w.writeAll("    /\\ UNCHANGED <<");
    var written: u32 = 0;
    var i = first;
    while (i < plan.count) : (i += 1) {
        if (i == skip) continue;
        if (written > 0) try w.writeAll(if (written % 16 == 0) ",\n        " else ", ");
        try w.print("v{d}", .{i});
        written += 1;
    }
    try w.writeAll(">>\n");
}

fn write_next(w: *Writer, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.first_action() < plan.count);
    if (plan.halt) try w.writeAll("Halt == UNCHANGED vars\n\n");
    try w.writeAll("Next ==\n");
    var i = plan.first_action();
    while (i < plan.count) : (i += 1) try w.print("    \\/ A{d}\n", .{i});
    if (plan.halt) try w.writeAll("    \\/ Halt\n");
    try w.writeAll("\n");
}

fn write_spec(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.live);
    assert(plan.budget == 0);
    try w.writeAll("Spec ==\n    /\\ Init\n    /\\ [][Next]_vars\n");
    var i = plan.first_action();
    while (i < plan.count) : (i += 1) {
        switch (rng.uintLessThan(u8, 5)) {
            0, 1 => try w.print("    /\\ WF_vars(A{d})\n", .{i}),
            2 => try w.print("    /\\ SF_vars(A{d})\n", .{i}),
            else => {},
        }
    }
    if (rng.uintLessThan(u8, 4) == 0) try w.writeAll("    /\\ WF_vars(Next)\n");
    try w.writeAll("\n");
}

fn write_inv(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.target < plan.count);
    assert(plan.inv != .domain or plan.vars[plan.target].kind == .function);
    const t = plan.vars[plan.target];
    switch (plan.inv) {
        .none => return,
        .random => {
            try w.writeAll("Inv == ");
            try write_pred(w, rng, plan, false);
        },
        .reach => try w.print("Inv == v{d} < {f}", .{ plan.target, int(t.hi) }),
        .domain => try w.print("Inv == DOMAIN v{d} = 1..{d}", .{ plan.target, t.len }),
    }
    try w.writeAll("\n\n");
}

fn write_cons(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.target < plan.count);
    assert(plan.cons != .trap or plan.inv == .reach);
    switch (plan.cons) {
        .none => return,
        .random => {
            try w.writeAll("Cons == ");
            try write_pred(w, rng, plan, false);
        },
        .trap => try w.print("Cons == v{d} < {f}", .{
            plan.target,
            int(plan.vars[plan.target].hi),
        }),
    }
    try w.writeAll("\n\n");
}

fn write_prop(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.live);
    assert(plan.count >= 1);
    try w.writeAll("Prop == ");
    switch (rng.uintLessThan(u8, 5)) {
        0 => try w.writeAll("<>"),
        1 => try w.writeAll("[]<>"),
        2 => {
            try write_pred(w, rng, plan, true);
            try w.writeAll(" ~> ");
        },
        3 => try w.writeAll("<>[]"),
        else => {
            try w.writeAll("[](");
            try write_pred(w, rng, plan, true);
            try w.writeAll(" => <>");
            try write_pred(w, rng, plan, true);
            return w.writeAll(")\n\n");
        },
    }
    try write_pred(w, rng, plan, true);
    try w.writeAll("\n\n");
}

// ==================================================================== actions and predicates

/// `packable` keeps to forms the bitpack tier compiles (the wide family must reach it); otherwise
/// some steps use forms only the general tier runs (`\E k \in DOMAIN f`, `\o`, inline `\/`).
fn write_step(w: *Writer, rng: Random, v: Var, i: u32, packable: bool) Writer.Error!void {
    assert(v.lo < v.hi);
    assert(v.mode != .budget);
    // Both random draws happen on every path, so the stream does not depend on `packable`.
    const general_only = rng.uintLessThan(u8, 4) == 0 and !packable;
    switch (v.kind) {
        .boolean => try step_boolean(w, rng, v, i),
        .integer => try step_integer(w, rng, v, i),
        .enumeration => try step_enum(w, rng, v, i),
        .subset => try step_subset(w, rng, v, i),
        .function => try step_function(w, rng, v, i, general_only),
        .sequence => try step_sequence(w, rng, v, i, general_only),
    }
}

fn step_boolean(w: *Writer, rng: Random, v: Var, i: u32) Writer.Error!void {
    assert(v.kind == .boolean);
    assert(v.lo == 0);
    assert(v.hi == 1);
    if (v.mode == .saturate) return w.print("~v{d} /\\ v{d}' = TRUE", .{ i, i });
    if (rng.boolean()) return w.print("v{d}' = ~v{d}", .{ i, i });
    return w.print("v{d}' = IF v{d} THEN FALSE ELSE TRUE", .{ i, i });
}

fn step_integer(w: *Writer, rng: Random, v: Var, i: u32) Writer.Error!void {
    assert(v.kind == .integer);
    assert(v.lo < v.hi);
    const lo = int(v.lo);
    const hi = int(v.hi);
    if (v.mode == .saturate) return w.print("v{d} < {f} /\\ v{d}' = v{d} + 1", .{ i, hi, i, i });
    switch (rng.uintLessThan(u8, 3)) {
        0 => try w.print("v{d}' = IF v{d} = {f} THEN {f} ELSE v{d} + 1", .{ i, i, hi, lo, i }),
        1 => try w.print("LET n == v{d} + {d} IN n <= {f} /\\ v{d}' = n", .{
            i, rng.intRangeAtMost(u8, 1, 2), hi, i,
        }),
        else => try w.print("\\E d \\in {{-1, 1}} : v{d} + d \\in {f}..{f} /\\ v{d}' = v{d} + d", .{
            i, lo, hi, i, i,
        }),
    }
}

fn step_enum(w: *Writer, rng: Random, v: Var, i: u32) Writer.Error!void {
    assert(v.kind == .enumeration);
    assert(v.lo == 0);
    assert(v.hi >= 1);
    if (v.mode == .saturate) return w.print("v{d} = \"e0\" /\\ v{d}' = \"e1\"", .{ i, i });
    if (rng.boolean()) {
        try w.writeAll("\\E e \\in ");
        try write_enum_set(w, v);
        return w.print(" : e /= v{d} /\\ v{d}' = e", .{ i, i });
    }
    return w.print("v{d}' = IF v{d} = \"e{d}\" THEN \"e0\" ELSE \"e{d}\"", .{ i, i, v.hi, v.hi });
}

fn step_subset(w: *Writer, rng: Random, v: Var, i: u32) Writer.Error!void {
    assert(v.kind == .subset);
    assert(v.len >= 1);
    if (v.mode == .saturate) return w.print(
        "\\E k \\in 1..{d} : k \\notin v{d} /\\ v{d}' = v{d} \\cup {{k}}",
        .{ v.len, i, i, i },
    );
    if (rng.boolean()) return w.print(
        "\\E k \\in 1..{d} : v{d}' = IF k \\in v{d} THEN v{d} \\ {{k}} ELSE v{d} \\cup {{k}}",
        .{ v.len, i, i, i, i },
    );
    return w.print(
        "\\E s \\in SUBSET (1..{d}) : s /= v{d} /\\ Cardinality(s) <= 1 + Cardinality(v{d})" ++
            " /\\ v{d}' = s",
        .{ v.len, i, i, i },
    );
}

fn step_function(w: *Writer, rng: Random, v: Var, i: u32, general: bool) Writer.Error!void {
    assert(v.kind == .function);
    assert(v.len >= 1);
    const lo = int(v.lo);
    const hi = int(v.hi);
    switch (v.mode) {
        .saturate => if (general) {
            try w.print(
                "\\E k \\in DOMAIN v{d} : v{d}[k] < {f} /\\ v{d}' = [v{d} EXCEPT ![k] = @ + 1]",
                .{ i, i, hi, i, i },
            );
        } else {
            try w.print(
                "\\E k \\in 1..{d} : v{d}[k] < {f} /\\ v{d}' = [v{d} EXCEPT ![k] = @ + 1]",
                .{ v.len, i, hi, i, i },
            );
        },
        .except_noop => if (rng.boolean()) {
            try w.print("v{d}' = [v{d} EXCEPT ![{d}] = @ + 1]", .{ i, i, v.len + 2 });
        } else {
            try w.print(
                "v{d}' = [v{d} EXCEPT ![0] = {f}, ![1] = IF @ = {f} THEN {f} ELSE @ + 1]",
                .{ i, i, hi, hi, lo },
            );
        },
        else => try w.print(
            "\\E k \\in 1..{d} : v{d}' = [v{d} EXCEPT ![k] = IF @ = {f} THEN {f} ELSE @ + 1]",
            .{ v.len, i, i, hi, lo },
        ),
    }
}

fn step_sequence(w: *Writer, rng: Random, v: Var, i: u32, general: bool) Writer.Error!void {
    assert(v.kind == .sequence);
    assert(v.len >= 1);
    const lo = int(v.lo);
    const hi = int(v.hi);
    if (v.mode == .saturate) return w.print("Len(v{d}) < {d} /\\ v{d}' = Append(v{d}, {f})", .{
        i, v.len, i, i, lo,
    });
    if (!general) return w.print(
        "Len(v{d}) < {d} /\\ \\E x \\in {f}..{f} : v{d}' = Append(v{d}, x)",
        .{ i, v.len, lo, hi, i, i },
    );
    if (rng.boolean()) return w.print(
        "(Len(v{d}) < {d} /\\ \\E x \\in {f}..{f} : v{d}' = Append(v{d}, x))" ++
            " \\/ (Len(v{d}) > 0 /\\ v{d}' = Tail(v{d}))",
        .{ i, v.len, lo, hi, i, i, i, i, i },
    );
    return w.print(
        "(Len(v{d}) > 0 /\\ v{d}' = [v{d} EXCEPT ![Len(v{d})] = IF @ = {f} THEN {f} ELSE @ + 1])" ++
            " \\/ (Len(v{d}) < {d} /\\ v{d}' = v{d} \\o <<{f}>>)",
        .{ i, i, i, i, hi, lo, i, v.len, i, i, lo },
    );
}

/// A random parenthesized state predicate over one or two variables. Without `bare` it is never
/// a lone atom, so invariants and constraints usually hold on the initial states.
fn write_pred(w: *Writer, rng: Random, plan: *const Plan, bare: bool) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.count <= vars_max);
    const a = rng.uintLessThan(u32, plan.count);
    const b = rng.uintLessThan(u32, plan.count);
    const shape = rng.uintLessThan(u8, 5);
    if (shape == 0 and bare) return write_atom(w, rng, plan, a);
    if (shape == 0) return write_pred_implies(w, rng, plan, a, b);
    const parts = [4][3][]const u8{
        .{ "~(", " /\\ ", ")" },
        .{ "(", " => ", ")" },
        .{ "(IF ", " THEN ", " ELSE " },
        .{ "(LET p == ", " IN p \\/ ", ")" },
    };
    const part = parts[shape - 1];
    try w.writeAll(part[0]);
    try write_atom(w, rng, plan, a);
    try w.writeAll(part[1]);
    try write_atom(w, rng, plan, b);
    try w.writeAll(part[2]);
    if (shape == 3) {
        try w.writeAll("~");
        try write_atom(w, rng, plan, a);
        try w.writeAll(")");
    }
}

/// `(a => b)` with `b` over the same variable, so it often has bite but rarely fails at once.
fn write_pred_implies(w: *Writer, rng: Random, plan: *const Plan, a: u32, b: u32) !void {
    assert(a < plan.count);
    assert(b < plan.count);
    try w.writeAll("(");
    try write_atom(w, rng, plan, b);
    try w.writeAll(" => ");
    try write_atom(w, rng, plan, a);
    try w.writeAll(")");
}

fn write_atom(w: *Writer, rng: Random, plan: *const Plan, i: u32) Writer.Error!void {
    assert(i < plan.count);
    const v = plan.vars[i];
    assert(v.lo < v.hi);
    try w.writeAll("(");
    switch (v.kind) {
        .boolean => try w.print("{s}v{d}", .{ if (rng.boolean()) "~" else "", i }),
        .integer => {
            const ops = [_][]const u8{ "=", "/=", "<=", ">=" };
            const op = ops[rng.uintLessThan(usize, ops.len)];
            const c = int(rng.intRangeAtMost(i32, v.lo, v.hi));
            try w.print("v{d} {s} {f}", .{ i, op, c });
        },
        .enumeration => try w.print("v{d} = \"e{d}\"", .{ i, rng.intRangeAtMost(i32, 0, v.hi) }),
        .subset => if (rng.boolean()) {
            try w.print("{d} \\in v{d}", .{ rng.intRangeAtMost(u8, 1, v.len), i });
        } else {
            try w.print("Cardinality(v{d}) >= {d}", .{ i, rng.intRangeAtMost(u8, 0, v.len) });
        },
        .function => try atom_function(w, rng, v, i),
        .sequence => if (rng.boolean()) {
            try w.print("Len(v{d}) = {d}", .{ i, rng.intRangeAtMost(u8, 0, v.len) });
        } else {
            const c = int(rng.intRangeAtMost(i32, v.lo, v.hi));
            try w.print("Len(v{d}) > 0 /\\ Head(v{d}) = {f}", .{ i, i, c });
        },
    }
    try w.writeAll(")");
}

fn atom_function(w: *Writer, rng: Random, v: Var, i: u32) Writer.Error!void {
    assert(v.kind == .function);
    assert(v.len >= 1);
    const c = int(rng.intRangeAtMost(i32, v.lo, v.hi));
    switch (rng.uintLessThan(u8, 3)) {
        0 => try w.print("v{d}[{d}] = {f}", .{ i, rng.intRangeAtMost(u8, 1, v.len), c }),
        1 => try w.print("\\A k \\in 1..{d} : v{d}[k] <= {f}", .{ v.len, i, c }),
        else => try w.print("\\E k \\in DOMAIN v{d} : v{d}[k] = {f}", .{ i, i, c }),
    }
}

fn write_cfg(w: *Writer, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.cons != .trap or plan.inv == .reach);
    try w.writeAll(if (plan.live) "SPECIFICATION Spec\n" else "INIT Init\nNEXT Next\n");
    try w.writeAll("INVARIANT TypeOK\n");
    if (plan.inv != .none) try w.writeAll("INVARIANT Inv\n");
    if (plan.cons != .none) try w.writeAll("CONSTRAINT Cons\n");
    if (plan.live) try w.writeAll("PROPERTY Prop\n");
    switch (plan.deadlock) {
        .default => {},
        .on => try w.writeAll("CHECK_DEADLOCK TRUE\n"),
        .off => try w.writeAll("CHECK_DEADLOCK FALSE\n"),
    }
}
