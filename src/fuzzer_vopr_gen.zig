//! VOPR++ case generators: records, sequences, bags, symmetry and liveness templates.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const Random = std.Random;
const Writer = std.Io.Writer;
const fuzzer_autosym = @import("fuzzer_autosym.zig");
const fuzzer_plan = @import("fuzzer_plan.zig");
const fuzzer_sym = @import("fuzzer_sym.zig");

const write_model_set = fuzzer_autosym.write_model_set;
const Buffers = fuzzer_plan.Buffers;
const module_name = fuzzer_plan.module_name;
const status_count = fuzzer_plan.status_count;
const write_check_deadlock = fuzzer_sym.write_check_deadlock;

// ==================================================================== VOPR++ synthetic fuzzer

pub const VoprPlusFamily = enum(u8) {
    rec_except_helper,
    seq_subset_choose,
    bags_combo,
    symmetry_explicit,
    auto_sym_combo,
    fairness_liveness,
};

pub const vopr_plus_family_count = @typeInfo(VoprPlusFamily).@"enum".field_names.len;

pub const VoprPlusFlags = struct {
    has_symmetry: bool = false,
    has_view: bool = false,
    has_action_constraint: bool = false,
    has_liveness: bool = false,
};

pub const VoprPlusCase = struct {
    seed: u64,
    family: VoprPlusFamily,
    flags: VoprPlusFlags = .{},
    tla: []const u8,
    cfg: []const u8,
};

pub const VoprPlusStats = struct {
    cases: u32 = 0,
    families: [vopr_plus_family_count]u32 = @splat(0),
    statuses: [status_count]u32 = @splat(0),
    bitpack_hits: u32 = 0,
    auto_sym_active: u32 = 0,
    disk_checks: u32 = 0,
    w4_checks: u32 = 0,
    tlc_checks: u32 = 0,
    with_symmetry: u32 = 0,
    with_view: u32 = 0,
    with_action_constraint: u32 = 0,
    with_liveness: u32 = 0,
    total_distinct: u64 = 0,

    pub fn record(
        self: *VoprPlusStats,
        case: *const VoprPlusCase,
        ref: *const types.CheckResult,
        used_bp: bool,
        sym_on: bool,
        tlc_ran: bool,
    ) void {
        assert(case.tla.len > 0);
        assert(case.cfg.len > 0);
        assert(ref.distinct <= ref.generated or ref.generated == 0);
        self.cases += 1;
        self.families[@backingInt(case.family)] += 1;
        self.statuses[@backingInt(ref.status)] += 1;
        if (used_bp) self.bitpack_hits += 1;
        if (sym_on) self.auto_sym_active += 1;
        self.disk_checks += 1;
        self.w4_checks += 1;
        if (tlc_ran) self.tlc_checks += 1;
        if (case.flags.has_symmetry) self.with_symmetry += 1;
        if (case.flags.has_view) self.with_view += 1;
        if (case.flags.has_action_constraint) self.with_action_constraint += 1;
        if (case.flags.has_liveness) self.with_liveness += 1;
        self.total_distinct += ref.distinct;
    }
};

fn write_vp_helper_mod(tw: *Writer, hi: u8) Writer.Error!void {
    assert(hi >= 1);
    assert(hi <= 4);
    assert(tw.buffer.len >= 1024);
    try tw.print(
        "---- MODULE VoprHelper ----\n" ++
            "EXTENDS Integers\n" ++
            "CONSTANTS Lo, Hi\n" ++
            "StepVal(v) == IF v < Hi THEN v + 1 ELSE Lo\n" ++
            "ClampVal(v) == IF v > Hi THEN Hi ELSE v\n" ++
            "====\n" ++
            "H == INSTANCE VoprHelper WITH Lo <- 0, Hi <- {d}\n\n",
        .{hi},
    );
}

fn write_vp_rec_actions(
    tw: *Writer,
    hi: u8,
    use_inst: bool,
    use_choose: bool,
    saturate: bool,
    ood_except: bool,
) Writer.Error!void {
    assert(hi >= 1);
    assert(hi <= 2);
    assert(tw.end > 0);
    const step_expr = if (use_inst)
        "H!StepVal(@)"
    else if (hi == 1)
        "1 - @"
    else
        "(IF @ < 2 THEN @ + 1 ELSE 0)";
    const sat_guard = if (saturate) "tbl[k].a < 1 /\\ " else "";
    if (use_choose) {
        try tw.print(
            "ActNested ==\n" ++
                "    /\\ LET k == CHOOSE i \\in 1..2 : \\A j \\in 1..2 :\n" ++
                "                   tbl[i].a < tbl[j].a \\/ " ++
                "(tbl[i].a = tbl[j].a /\\ i <= j)\n" ++
                "        IN {s}tbl' = [tbl EXCEPT ![k].a = {s}, ![k].b = ~@]\n" ++
                "    /\\ rec' = [rec EXCEPT !.x = IF @ < {d} THEN @ + 1 ELSE 0]\n" ++
                "    /\\ UNCHANGED aux\n\n",
            .{ sat_guard, step_expr, hi },
        );
    } else {
        try tw.print(
            "ActNested ==\n" ++
                "    /\\ \\E k \\in 1..2 : {s}tbl' = " ++
                "[tbl EXCEPT ![k].a = {s}, ![k].b = ~@]\n" ++
                "    /\\ rec' = [rec EXCEPT !.x = IF @ < {d} THEN @ + 1 ELSE 0]\n" ++
                "    /\\ UNCHANGED aux\n\n",
            .{ sat_guard, step_expr, hi },
        );
    }
    if (saturate) {
        try tw.writeAll(
            "ActMulti ==\n" ++
                "    /\\ aux = 0 /\\ aux' = 1\n" ++
                "    /\\ tbl' = [tbl EXCEPT ![1].b = ~@, ![2].b = ~@]\n" ++
                "    /\\ rec' = [rec EXCEPT !.tag = \"q\"]\n\n",
        );
    } else {
        const ood = if (ood_except) ", ![9].a = 0" else "";
        try tw.print(
            "ActMulti ==\n" ++
                "    /\\ LET nv == IF rec.x < {d} THEN rec.x + 1 ELSE 0\n" ++
                "        IN tbl' = [tbl EXCEPT ![1].a = nv, ![2].b = ~@{s}]\n" ++
                "    /\\ rec' = [rec EXCEPT !.tag = " ++
                "IF @ = \"p\" THEN \"q\" ELSE \"p\"]\n" ++
                "    /\\ aux' = 1 - aux\n\n",
            .{ hi, ood },
        );
    }
}

fn gen_vp_rec_except(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0);
    assert(cw.end == 0);
    const saturate = rng.uintLessThan(u8, 4) == 0;
    const hi: u8 = if (saturate) 1 else rng.intRangeAtMost(u8, 1, 2);
    const use_inst = rng.boolean();
    const use_view = rng.uintLessThan(u8, 3) == 0;
    const use_act = rng.boolean();
    const use_choose = rng.boolean();
    const bug_inv = rng.uintLessThan(u8, 5) == 0;
    const check_dl = rng.boolean();
    const ood_except = rng.boolean();
    try tw.print(
        "---- MODULE {s} ----\nEXTENDS Integers, FiniteSets\n\n" ++
            "VARIABLES tbl, rec, aux\n\n",
        .{module_name},
    );
    if (use_inst) try write_vp_helper_mod(tw, hi);
    try tw.print(
        "TypeOK ==\n" ++
            "    /\\ tbl \\in [1..2 -> [a : 0..{d}, b : BOOLEAN]]\n" ++
            "    /\\ rec \\in [x : 0..{d}, tag : {{\"p\", \"q\"}}]\n" ++
            "    /\\ aux \\in 0..1\n\n" ++
            "Init ==\n" ++
            "    /\\ tbl = [k \\in 1..2 |-> [a |-> 0, b |-> FALSE]]\n" ++
            "    /\\ rec = [x |-> 0, tag |-> \"p\"]\n" ++
            "    /\\ aux = 0\n\n",
        .{ hi, hi },
    );
    try write_vp_rec_actions(tw, hi, use_inst, use_choose, saturate, ood_except);
    try tw.writeAll("Next == ActNested \\/ ActMulti\n");
    if (use_view) try tw.writeAll("View == <<tbl, rec>>\n");
    if (use_act) {
        try tw.print(
            "ActCons == ~(rec'.x = {d} /\\ aux' = 1 /\\ rec.x = 0)\n",
            .{hi},
        );
    }
    if (bug_inv) {
        try tw.print("Inv == ~(tbl[1].a = {d} /\\ rec.x = {d})\n", .{ hi, hi });
    } else {
        try tw.print(
            "Inv == (\\A i \\in DOMAIN tbl : tbl[i].a \\in 0..{d}) /\\ " ++
                "rec.x \\in 0..{d}\n",
            .{ hi, hi },
        );
    }
    try tw.writeAll("====\n");
    return write_vp_cfg(cw, tw, true, 0, false, use_view, use_act, check_dl);
}

fn write_vp_seq_actions(
    tw: *Writer,
    seq_max: u8,
    set_hi: u8,
    with_rec: bool,
    saturate: bool,
) Writer.Error!void {
    assert(seq_max >= 2);
    assert(seq_max <= 3);
    assert(set_hi >= 2);
    assert(set_hi <= 3);
    if (with_rec) {
        try tw.print(
            "ActPush ==\n" ++
                "    /\\ Len(q) < {d}\n" ++
                "    /\\ \\E x \\in 1..2 : LET nxt == Append(q, x) IN\n" ++
                "        /\\ q' = nxt\n" ++
                "        /\\ s' = UNION {{s, {{x}}}}\n" ++
                "        /\\ meta' = [meta EXCEPT !.last = Head(nxt)]\n\n" ++
                "ActPop ==\n" ++
                "    /\\ Len(q) > 0 {s}\n" ++
                "    /\\ q' = Tail(q)\n" ++
                "    /\\ meta' = [meta EXCEPT !.last = Head(q), !.shrunk = TRUE]\n" ++
                "    /\\ UNCHANGED s\n\n" ++
                "ActSub ==\n" ++
                "    /\\ Len(q) >= 2\n" ++
                "    /\\ LET sub == SubSeq(q, 1, Len(q) - 1) IN\n" ++
                "        /\\ q' = sub\n" ++
                "        /\\ s' = s \\ {{q[Len(q)]}}\n" ++
                "        /\\ meta' = [meta EXCEPT !.shrunk = TRUE]\n\n" ++
                "ActPick ==\n" ++
                "    /\\ \\E sub \\in SUBSET (1..{d}) : sub /= {{}} /\\\n" ++
                "        LET best == CHOOSE x \\in sub : \\A y \\in sub : x <= y IN\n" ++
                "        /\\ s' = UNION {{s \\ sub, {{best}}}}\n" ++
                "        /\\ meta' = [meta EXCEPT !.last = best]\n" ++
                "        /\\ UNCHANGED q\n\n",
            .{ seq_max, if (saturate) "/\\ ~meta.shrunk" else "", set_hi },
        );
    } else {
        try tw.print(
            "ActPush ==\n" ++
                "    /\\ Len(q) < {d}\n" ++
                "    /\\ \\E x \\in 1..2 : q' = Append(q, x) /\\ " ++
                "s' = s \\cup {{x}} /\\ last' = x\n\n" ++
                "ActPop ==\n" ++
                "    /\\ Len(q) > 0 /\\ q' = Tail(q) /\\ last' = Head(q) /\\ " ++
                "UNCHANGED s\n\n" ++
                "ActSub ==\n" ++
                "    /\\ Len(q) >= 2 /\\ q' = SubSeq(q, 1, Len(q) - 1) /\\ " ++
                "UNCHANGED <<s, last>>\n\n" ++
                "ActPick ==\n" ++
                "    /\\ \\E sub \\in SUBSET (1..{d}) : sub /= {{}} /\\\n" ++
                "        LET best == CHOOSE x \\in sub : \\A y \\in sub : x <= y IN\n" ++
                "        s' = UNION {{s \\ sub, {{best}}}} /\\ " ++
                "last' = best /\\ UNCHANGED q\n\n",
            .{ seq_max, set_hi },
        );
    }
}

fn gen_vp_seq_subset(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0);
    assert(cw.end == 0);
    const with_rec = rng.uintLessThan(u8, 3) != 0;
    const seq_max: u8 = rng.intRangeAtMost(u8, 2, 3);
    const set_hi: u8 = if (seq_max == 3) 2 else rng.intRangeAtMost(u8, 2, 3);
    const use_view = with_rec and rng.uintLessThan(u8, 3) == 0;
    const use_act = rng.boolean();
    const bug_inv = rng.uintLessThan(u8, 5) == 0;
    const saturate = with_rec and rng.uintLessThan(u8, 5) == 0;
    const check_dl = rng.boolean();
    try tw.print("---- MODULE {s} ----\nEXTENDS Integers, Sequences, FiniteSets\n\n", .{
        module_name,
    });
    if (with_rec) {
        try tw.print(
            "VARIABLES q, s, meta\n\n" ++
                "TypeOK == q \\in Seq(1..2) /\\ Len(q) <= {d} /\\ s \\subseteq 1..{d} /\\\n" ++
                "          meta \\in [last : 0..{d}, shrunk : BOOLEAN]\n" ++
                "Init == q = <<>> /\\ s = {{}} /\\ " ++
                "meta = [last |-> 0, shrunk |-> FALSE]\n\n",
            .{ seq_max, set_hi, set_hi },
        );
    } else {
        try tw.print(
            "VARIABLES q, s, last\n\n" ++
                "TypeOK ==\n    /\\ q \\in Seq(1..2) /\\ Len(q) <= {d}\n" ++
                "    /\\ s \\subseteq 1..{d}\n    /\\ last \\in 0..{d}\n" ++
                "Init == q = <<>> /\\ s = {{}} /\\ last = 0\n\n",
            .{ seq_max, set_hi, set_hi },
        );
    }
    try write_vp_seq_actions(tw, seq_max, set_hi, with_rec, saturate);
    try tw.writeAll(if (saturate)
        "Next == ActPush \\/ ActPop\n"
    else
        "Next == ActPush \\/ ActPop \\/ ActSub \\/ ActPick\n");
    if (use_view) try tw.writeAll("View == <<q, s>>\n");
    if (use_act) {
        try tw.print(
            "ActCons == Len(q') <= {d} /\\ (Len(q) = 0 \\/ Len(q') >= Len(q) - 1)\n",
            .{seq_max},
        );
    }
    if (bug_inv) {
        try tw.print("Inv == ~(Len(q) = {d} /\\ Cardinality(s) >= 2)\n", .{seq_max});
    } else {
        try tw.print("Inv == Len(q) <= {d} /\\ Cardinality(s) <= {d}\n", .{ seq_max, set_hi });
    }
    try tw.writeAll("====\n");
    return write_vp_cfg(cw, tw, true, 0, false, use_view, use_act, check_dl);
}

fn gen_vp_bags(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0);
    assert(cw.end == 0);
    const cap: u8 = rng.intRangeAtMost(u8, 2, 3);
    const init_nonempty = rng.boolean();
    const use_view = rng.uintLessThan(u8, 3) == 0;
    const use_act = rng.boolean();
    const bug_inv = rng.uintLessThan(u8, 5) == 0;
    const allow_rem = rng.uintLessThan(u8, 4) != 0;
    const check_dl = rng.boolean();
    try tw.print(
        "---- MODULE {s} ----\nEXTENDS Integers, Sequences, FiniteSets, Bags\n\n" ++
            "VARIABLES bg, log, info\n\n" ++
            "Init ==\n    /\\ bg = {s}\n    /\\ log = <<>>\n" ++
            "    /\\ info = [cnt |-> {d}, non_empty |-> {s}]\n\n" ++
            "ActAdd ==\n" ++
            "    /\\ BagCardinality(bg) < {d}\n" ++
            "    /\\ \\E k \\in 1..2 : LET nb == bg (+) SetToBag({{k}}) IN\n" ++
            "        /\\ bg' = nb\n" ++
            "        /\\ log' = IF Len(log) < 2 THEN Append(log, k) " ++
            "ELSE SubSeq(Append(log, k), 2, 3)\n" ++
            "        /\\ info' = [info EXCEPT !.cnt = BagCardinality(nb), " ++
            "!.non_empty = TRUE]\n\n" ++
            "ActRem ==\n" ++
            "    /\\ bg /= EmptyBag\n" ++
            "    /\\ \\E k \\in BagToSet(bg) : LET nb == bg (-) SetToBag({{k}}) IN\n" ++
            "        /\\ bg' = nb\n" ++
            "        /\\ log' = IF Len(log) > 0 THEN Tail(log) ELSE <<>>\n" ++
            "        /\\ info' = [info EXCEPT !.cnt = BagCardinality(nb), " ++
            "!.non_empty = (nb /= EmptyBag)]\n\n" ++
            "ActUnion ==\n" ++
            "    /\\ BagCardinality(bg) < 2\n" ++
            "    /\\ LET pick == CHOOSE k \\in 1..2 : \\A j \\in 1..2 :\n" ++
            "                      CopiesIn(k, bg) < CopiesIn(j, bg) \\/\n" ++
            "                      (CopiesIn(k, bg) = CopiesIn(j, bg) /\\ k <= j)\n" ++
            "            nb == BagUnion({{bg, SetToBag({{pick}})}})\n" ++
            "        IN /\\ bg' = nb\n" ++
            "           /\\ info' = [info EXCEPT !.cnt = BagCardinality(nb), " ++
            "!.non_empty = TRUE]\n" ++
            "           /\\ UNCHANGED log\n\n",
        .{
            module_name,
            if (init_nonempty) "SetToBag({1})" else "EmptyBag",
            @as(u8, if (init_nonempty) 1 else 0),
            if (init_nonempty) "TRUE" else "FALSE",
            cap,
        },
    );
    try tw.writeAll(if (allow_rem)
        "Next == ActAdd \\/ ActRem \\/ ActUnion\n"
    else
        "Next == ActAdd \\/ ActUnion\n");
    if (use_view) try tw.writeAll("View == <<bg, log>>\n");
    if (use_act) {
        try tw.print("ActCons == BagCardinality(bg') <= {d} /\\ Len(log') <= 2\n", .{cap});
    }
    try tw.print(
        "Inv ==\n    /\\ IsABag(bg) /\\ EmptyBag \\sqsubseteq bg\n" ++
            "    /\\ BagToSet(bg) \\subseteq 1..2 /\\ info.cnt = BagCardinality(bg)\n" ++
            "    /\\ \\A b \\in SubBag(bg) : BagCardinality(b) <= BagCardinality(bg)\n" ++
            "    /\\ {s}\n====\n",
        .{if (bug_inv) "BagCardinality(bg) < 2" else "BagCardinality(bg) <= 3"},
    );
    return write_vp_cfg(cw, tw, false, 0, false, use_view, use_act, check_dl);
}

fn write_vp_cfg(
    cw: *Writer,
    tw: *const Writer,
    has_typeok: bool,
    n_nodes: u8,
    has_sym: bool,
    use_view: bool,
    use_act: bool,
    check_dl: bool,
) Writer.Error!VoprPlusFlags {
    assert(tw.end > 0);
    assert(cw.end == 0);
    if (n_nodes > 0) {
        try cw.writeAll("CONSTANT Nodes = ");
        try write_model_set(cw, "n", n_nodes);
        try cw.writeAll("\n");
    }
    if (has_sym) try cw.writeAll("SYMMETRY Perms\n");
    try cw.writeAll("INIT Init\nNEXT Next\n");
    if (has_typeok) try cw.writeAll("INVARIANT TypeOK\n");
    try cw.writeAll("INVARIANT Inv\n");
    if (use_view) try cw.writeAll("VIEW View\n");
    if (use_act) try cw.writeAll("ACTION_CONSTRAINT ActCons\n");
    try write_check_deadlock(cw, check_dl);
    assert(cw.end > 0);
    return .{ .has_symmetry = has_sym, .has_view = use_view, .has_action_constraint = use_act };
}

const VoprTemplate = struct {
    has_sym: bool,
    a1: []const u8,
    a2: []const u8,
    a3: []const u8,
    view: ?[]const u8,
    act_cons: []const u8,
    inv_bug: []const u8,
    inv_ok: []const u8,
};

const vp_sym_tpls = [2]VoprTemplate{
    .{
        .has_sym = true,
        .a1 = "ActBump(n)",
        .a2 = " \\/ ActReset(n)",
        .a3 = "ActPair(n, m)",
        .view = "View == <<st, grp>>\n",
        .act_cons = "ActCons == Cardinality(grp') <= Cardinality(Nodes) " ++
            "/\\ ~(aux = 1 /\\ aux' = 1 /\\ grp = grp')\n",
        .inv_bug = "Cardinality(grp) < Cardinality(Nodes)",
        .inv_ok = "\\A n \\in Nodes : st[n].lvl \\in 0..1",
    },
    .{
        .has_sym = false,
        .a1 = "ActInc(n)",
        .a2 = " \\/ ActDrop(n)",
        .a3 = "ActTransfer(n, m)",
        .view = null,
        .act_cons = "ActCons == Cardinality(chosen') <= Cardinality(Nodes)\n",
        .inv_bug = "Cardinality(chosen) < Cardinality(Nodes)",
        .inv_ok = "\\A n \\in Nodes : st[n].cnt >= 0",
    },
};

fn gen_vp_sym_tpl(rng: Random, tw: *Writer, cw: *Writer, idx: u1) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0);
    assert(cw.end == 0);
    const tpl = vp_sym_tpls[idx];
    const n_nodes: u8 = rng.intRangeAtMost(u8, 2, 3);
    const hi: u8 = if (n_nodes == 3) 1 else 2;
    const use_view = if (tpl.has_sym) rng.uintLessThan(u8, 3) == 0 else false;
    const use_act = if (tpl.has_sym) rng.boolean() else rng.uintLessThan(u8, 5) < 2;
    const bug_inv = rng.uintLessThan(u8, 5) == 0;
    const allow_extra = rng.uintLessThan(u8, 4) != 0;
    const check_dl = rng.boolean();
    if (tpl.has_sym) {
        try tw.print(
            "---- MODULE {s} ----\nEXTENDS Integers, FiniteSets, TLC\n\n" ++
                "CONSTANTS Nodes\nVARIABLES st, grp, aux\n\n" ++
                "Perms == Permutations(Nodes)\n" ++
                "Init ==\n    /\\ st = [n \\in Nodes |-> [lvl |-> 0, active |-> FALSE]]\n" ++
                "    /\\ grp = {{}}\n    /\\ aux = 0\n\n" ++
                "ActBump(n) ==\n    /\\ st[n].lvl < 1\n" ++
                "    /\\ LET nxt == st[n].lvl + 1 IN\n" ++
                "        st' = [st EXCEPT ![n].lvl = nxt, ![n].active = TRUE]\n" ++
                "    /\\ grp' = UNION {{grp, {{n}}}}\n    /\\ aux' = 1 - aux\n\n" ++
                "ActPair(n, m) ==\n    /\\ n /= m /\\ st[n].active /\\ ~st[m].active\n" ++
                "    /\\ st' = [st EXCEPT ![n].active = FALSE, ![m].active = TRUE]\n" ++
                "    /\\ grp' = (grp \\ {{n}}) \\cup {{m}}\n    /\\ UNCHANGED aux\n\n" ++
                "ActReset(n) ==\n    /\\ st[n].lvl = 1\n" ++
                "    /\\ st' = [st EXCEPT ![n].lvl = 0, ![n].active = FALSE]\n" ++
                "    /\\ grp' = grp \\ {{n}}\n    /\\ aux' = 0\n\n",
            .{module_name},
        );
    } else {
        try tw.print(
            "---- MODULE {s} ----\nEXTENDS Integers, FiniteSets\n\n" ++
                "CONSTANTS Nodes\nVARIABLES st, chosen\n\n" ++
                "Init ==\n    /\\ st = [n \\in Nodes |-> [cnt |-> 0, flag |-> FALSE]]\n" ++
                "    /\\ chosen = {{}}\n\n" ++
                "ActInc(n) ==\n    /\\ st[n].cnt < {d}\n" ++
                "    /\\ LET nxt == st[n].cnt + 1 IN\n" ++
                "        st' = [st EXCEPT ![n].cnt = nxt, ![n].flag = (nxt = {d})]\n" ++
                "    /\\ chosen' = UNION {{chosen, {{n}}}}\n\n" ++
                "ActTransfer(n, m) ==\n    /\\ n /= m /\\ st[n].cnt > 0 /\\ st[m].cnt < {d}\n" ++
                "    /\\ st' = [st EXCEPT ![n].cnt = @ - 1, ![m].cnt = @ + 1]\n" ++
                "    /\\ chosen' = chosen \\ {{n}}\n\n" ++
                "ActDrop(n) ==\n    /\\ n \\in chosen /\\ chosen' = chosen \\ {{n}} /\\ " ++
                "UNCHANGED st\n\n",
            .{ module_name, hi, hi, hi },
        );
    }
    try tw.print("Next == (\\E n \\in Nodes : {s}{s}) \\/ (\\E n, m \\in Nodes : {s})\n", .{
        tpl.a1, if (allow_extra) tpl.a2 else "", tpl.a3,
    });
    if (use_view) if (tpl.view) |vl| try tw.writeAll(vl);
    if (use_act) try tw.writeAll(tpl.act_cons);
    try tw.print("Inv == {s}\n====\n", .{if (bug_inv) tpl.inv_bug else tpl.inv_ok});
    return write_vp_cfg(cw, tw, false, n_nodes, tpl.has_sym, use_view, use_act, check_dl);
}

fn write_vp_live_tail(
    rng: Random,
    tw: *Writer,
    cw: *Writer,
    use_act: bool,
    props: [4][]const u8,
    inv_name: []const u8,
    extra_inv_def: ?[]const u8,
) Writer.Error!VoprPlusFlags {
    assert(inv_name.len > 0);
    assert(tw.end > 0);
    const fair_a = rng.boolean();
    const strong_b = rng.boolean();
    const prop_kind = rng.uintLessThan(u8, 4);
    if (fair_a) try tw.writeAll(" /\\ WF_vars(ActA)");
    if (strong_b) try tw.writeAll(" /\\ SF_vars(ActB)");
    try tw.writeAll("\n");
    if (use_act) try tw.writeAll("ActCons == Len(q') <= 2\n");
    try tw.print("Prop == {s}\n", .{props[prop_kind]});
    if (extra_inv_def) |def| try tw.writeAll(def);
    try tw.writeAll("====\n");
    try cw.print("SPECIFICATION Spec\nINVARIANT {s}\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n", .{
        inv_name,
    });
    if (use_act) try cw.writeAll("ACTION_CONSTRAINT ActCons\n");
    assert(cw.end > 0);
    return .{ .has_action_constraint = use_act, .has_liveness = true };
}

fn gen_vp_live_packed(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0);
    assert(cw.end == 0);
    const use_inst = rng.boolean();
    const use_act = rng.uintLessThan(u8, 3) == 0;
    try tw.print(
        "---- MODULE {s} ----\nEXTENDS Integers, Sequences, FiniteSets\n\n" ++
            "VARIABLES pc, q, s, f\nvars == <<pc, q, s, f>>\n\n",
        .{module_name},
    );
    if (use_inst) try write_vp_helper_mod(tw, 2);
    const inc_pc = if (use_inst) "H!StepVal(pc)" else "(IF pc < 2 THEN pc + 1 ELSE 0)";
    try tw.print(
        "TypeOK ==\n    /\\ pc \\in 0..2\n    /\\ q \\in Seq(1..2) /\\ Len(q) <= 2\n" ++
            "    /\\ s \\subseteq 1..2\n    /\\ f \\in [1..2 -> 0..1]\n\n" ++
            "Init == pc = 0 /\\ q = <<>> /\\ s = {{}} /\\ f = [k \\in 1..2 |-> 0]\n\n" ++
            "ActA ==\n    /\\ pc < 2 /\\ pc' = {s}\n" ++
            "    /\\ q' = IF Len(q) < 2 THEN Append(q, 1) ELSE Tail(q)\n" ++
            "    /\\ s' = s \\cup {{1}} /\\ f' = [f EXCEPT ![1] = 1 - @]\n\n" ++
            "ActB ==\n    /\\ pc = 2 /\\ pc' = 0\n" ++
            "    /\\ q' = IF Len(q) > 0 THEN Tail(q) ELSE <<>>\n" ++
            "    /\\ s' = s \\ {{1}} /\\ f' = [f EXCEPT ![2] = 1 - @]\n\n" ++
            "ActIdle == pc' = pc /\\ UNCHANGED <<q, s, f>>\n\n" ++
            "Next == ActA \\/ ActB \\/ ActIdle\nSpec == Init /\\ [][Next]_vars",
        .{inc_pc},
    );
    const props = [4][]const u8{
        "<>(pc = 2)", "[]<>(pc = 0)", "(pc = 1) ~> (pc = 2)", "<>[] (pc \\in 0..2)",
    };
    return write_vp_live_tail(rng, tw, cw, use_act, props, "TypeOK", null);
}

fn gen_vp_live_rich(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0);
    assert(cw.end == 0);
    const use_bags = rng.boolean();
    const use_inst = rng.boolean();
    const use_act = rng.uintLessThan(u8, 3) == 0;
    try tw.print(
        "---- MODULE {s} ----\nEXTENDS Integers, Sequences, FiniteSets{s}\n\n" ++
            "VARIABLES tbl, q, bag_or_set\nvars == <<tbl, q, bag_or_set>>\n\n",
        .{ module_name, if (use_bags) ", Bags" else "" },
    );
    if (use_inst) try write_vp_helper_mod(tw, 1);
    const step_a = if (use_inst) "H!StepVal(@)" else "1 - @";
    const init_bs = if (use_bags) "EmptyBag" else "{}";
    const upd_add = if (use_bags)
        "IF BagCardinality(bag_or_set) < 2 THEN bag_or_set (+) SetToBag({1}) ELSE bag_or_set"
    else
        "UNION {bag_or_set, {1}}";
    const upd_rem = if (use_bags)
        "IF BagIn(1, bag_or_set) THEN bag_or_set (-) SetToBag({1}) ELSE EmptyBag"
    else
        "bag_or_set \\ {1}";
    try tw.print(
        "Init ==\n    /\\ tbl = [k \\in 1..2 |-> [a |-> 0, b |-> FALSE]]\n" ++
            "    /\\ q = <<>> /\\ bag_or_set = {s}\n\n" ++
            "ActA ==\n    /\\ LET k == CHOOSE i \\in 1..2 : \\A j \\in 1..2 :\n" ++
            "                   tbl[i].a < tbl[j].a \\/ " ++
            "(tbl[i].a = tbl[j].a /\\ i <= j)\n" ++
            "        IN tbl' = [tbl EXCEPT ![k].a = {s}, ![k].b = ~@]\n" ++
            "    /\\ q' = IF Len(q) < 2 THEN Append(q, 1) ELSE SubSeq(q, 2, Len(q))\n" ++
            "    /\\ bag_or_set' = {s}\n\n" ++
            "ActB ==\n    /\\ Len(q) > 0\n" ++
            "    /\\ tbl' = [tbl EXCEPT ![1].a = 0, ![2].a = 0]\n" ++
            "    /\\ q' = Tail(q)\n    /\\ bag_or_set' = {s}\n\n" ++
            "Next == ActA \\/ ActB\nSpec == Init /\\ [][Next]_vars",
        .{ init_bs, step_a, upd_add, upd_rem },
    );
    const props = [4][]const u8{
        "<>(tbl[1].a = 1)",             "[]<>(Len(q) = 0)",
        "(Len(q) > 0) ~> (Len(q) = 0)", "<>[] (tbl[1].a \\in 0..1)",
    };
    const inv = "Inv == tbl[1].a \\in 0..1 /\\ Len(q) <= 2\n";
    return write_vp_live_tail(rng, tw, cw, use_act, props, "Inv", inv);
}

pub fn generate_vopr_plus(bufs: *Buffers, seed: u64) Writer.Error!VoprPlusCase {
    assert(bufs.tla.len >= 4096);
    assert(bufs.cfg.len >= 256);
    var prng = Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const fam: VoprPlusFamily = @fromBackingInt(@intCast(seed % vopr_plus_family_count));
    var tw = Writer.fixed(&bufs.tla);
    var cw = Writer.fixed(&bufs.cfg);
    const flags = switch (fam) {
        .rec_except_helper => try gen_vp_rec_except(rng, &tw, &cw),
        .seq_subset_choose => try gen_vp_seq_subset(rng, &tw, &cw),
        .bags_combo => try gen_vp_bags(rng, &tw, &cw),
        .symmetry_explicit => try gen_vp_sym_tpl(rng, &tw, &cw, 0),
        .auto_sym_combo => try gen_vp_sym_tpl(rng, &tw, &cw, 1),
        .fairness_liveness => if (rng.boolean())
            try gen_vp_live_packed(rng, &tw, &cw)
        else
            try gen_vp_live_rich(rng, &tw, &cw),
    };
    const tla = tw.buffered();
    const cfg = cw.buffered();
    assert(tla.len > 0);
    assert(cfg.len > 0);
    return .{ .seed = seed, .family = fam, .flags = flags, .tla = tla, .cfg = cfg };
}
