//! Unit tests for `typecheck.zig` (Snowcat TS 1.2 & legacy TS 1 typechecker).
const std = @import("std");
const btor2_fallback = @import("btor2_fallback.zig");
const core_desugar = @import("core_desugar.zig");
const eval = @import("eval.zig");
const symbolic_infer = @import("symbolic_infer.zig");
const symbolic_schema = @import("symbolic_schema.zig");
const test_support = @import("test_support.zig");
const typecheck = @import("typecheck.zig");

const testing = std.testing;
const check_source = typecheck.check_source;
const format_json = typecheck.format_json;
const format_text = typecheck.format_text;

test "typecheck: full Snowcat TS 1.2 grammar with aliases, row records, and variants" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE SnowcatValid ----
        \\EXTENDS Integers, Sequences, Apalache, Variants, Option
        \\(*
        \\  @typeAlias: pid = PID;
        \\  @typeAlias: entry = {
        \\    // numeric id
        \\    id: Int,
        \\    tag: Str
        \\  };
        \\  @typeAlias: msg = Ping(Int) | Pong({ ok: Bool, id: Int });
        \\*)
        \\Typedefs == TRUE
        \\
        \\CONSTANTS
        \\  \* @type: Set($pid);
        \\  Procs
        \\
        \\VARIABLES
        \\  \* @type: $pid -> Int;
        \\  clock,
        \\  \* @type: Set($msg);
        \\  msgs,
        \\  \* @type: Seq($entry);
        \\  log,
        \\  \* @type: Some(Int) | None(UNIT);
        \\  leader
        \\
        \\\* @type: ({ id: Int, a }) => Int;
        \\GetId(r) == r.id
        \\
        \\\* @type: (Int, Str) => <<Int, Str>>;
        \\MkPair(n, s) == <<n, s>>
        \\
        \\Init ==
        \\  /\ clock := [p \in Procs |-> 0]
        \\  /\ msgs := { Variant("Ping", 1), Variant("Pong", [ok |-> TRUE, id |-> 2]) }
        \\  /\ log := <<[id |-> 1, tag |-> "init"]>>
        \\  /\ leader := Some(1)
        \\
        \\Next ==
        \\  /\ \E p \in Procs :
        \\       clock' := [clock EXCEPT ![p] = @ + 1]
        \\  /\ msgs' := msgs \cup { Variant("Ping", GetId(Head(log))) }
        \\  /\ log' := Append(log, [id |-> 2, tag |-> "step"])
        \\  /\ leader' := OptionMap(LAMBDA x : x + 1, leader)
        \\
        \\Inv ==
        \\  /\ ApaFoldSet(LAMBDA acc, x : acc + x, 0, VariantFilter("Ping", msgs)) >= 0
        \\  /\ OptionGetOrElse(leader, 0) >= 0
        \\  /\ MkPair(1, "a")[1] = 1
        \\====
    ;
    var res = try check_source(gpa, spec);
    defer res.deinit(gpa);
    try testing.expect(!res.has_errors());
    try testing.expectEqual(@as(u32, 3), res.alias_count);
    try testing.expectEqual(@as(usize, 4), res.var_types.items.len);

    const js = try format_json(gpa, "SnowcatValid.tla", &res);
    defer gpa.free(js);
    try testing.expect(std.mem.indexOf(u8, js, "\"ok\":true") != null);
}

test "typecheck: detects type mismatch, missing field, arity mismatch, undeclared alias" {
    const gpa = testing.allocator;
    const bad =
        \\---- MODULE SnowcatBad ----
        \\EXTENDS Integers
        \\VARIABLES
        \\  \* @type: Int;
        \\  x,
        \\  \* @type: $missingAlias;
        \\  bad_alias,
        \\  \* @type: { a: Int, b: Str };
        \\  rec
        \\
        \\\* @type: (Int, Int) => Int;
        \\Add(p, q) == p + q
        \\
        \\BadArithmetic == x + "not_an_int"
        \\BadField == rec.nonexistent
        \\BadArity == Add(1)
        \\BadPrime == x' = "oops"
        \\====
    ;
    var res = try check_source(gpa, bad);
    defer res.deinit(gpa);
    try testing.expect(res.has_errors());

    var saw_alias = false;
    var saw_mismatch = false;
    var saw_field = false;
    var saw_arity = false;
    for (res.diagnostics.items) |d| {
        if (d.code == .undeclared_alias) saw_alias = true;
        if (d.code == .type_mismatch) saw_mismatch = true;
        if (d.code == .missing_field) saw_field = true;
        if (d.code == .arity_mismatch) saw_arity = true;
    }
    try testing.expect(saw_alias);
    try testing.expect(saw_mismatch);
    try testing.expect(saw_field);
    try testing.expect(saw_arity);

    const txt = try format_text(gpa, "SnowcatBad.tla", &res);
    defer gpa.free(txt);
    try testing.expect(std.mem.indexOf(u8, txt, "SnowcatBad.tla:") != null);
}

test "typecheck: detects closed variant tag mismatch and tuple out-of-bounds" {
    const gpa = testing.allocator;
    const bad =
        \\---- MODULE VariantBad ----
        \\EXTENDS Variants
        \\VARIABLE
        \\  \* @type: A(Int) | B(Str);
        \\  v,
        \\  \* @type: <<Int, Str>>;
        \\  pair
        \\Init ==
        \\  /\ v = Variant("C", 1)
        \\  /\ pair[3] = 0
        \\====
    ;
    var res = try check_source(gpa, bad);
    defer res.deinit(gpa);
    var saw_variant = false;
    var saw_oob = false;
    for (res.diagnostics.items) |d| {
        if (d.code == .variant_mismatch) saw_variant = true;
        if (d.code == .index_out_of_bounds) saw_oob = true;
    }
    try testing.expect(saw_variant);
    try testing.expect(saw_oob);
}

test "typecheck: supports legacy TS 1 record syntax [f: T] and LET annotations" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE LegacyRec ----
        \\EXTENDS Integers
        \\VARIABLE
        \\  \* @type: [ a: Int, b: Bool ];
        \\  r
        \\Init ==
        \\  LET \* @type: Int => Int;
        \\      Inc(n) == n + 1
        \\  IN r = [a |-> Inc(0), b |-> TRUE]
        \\====
    ;
    var res = try check_source(gpa, spec);
    defer res.deinit(gpa);
    try testing.expect(!res.has_errors());
}

test "typecheck: TypedHints untyped no-op, annotated helpers, and error bail" {
    const gpa = testing.allocator;
    const cases = [_]struct { src: []const u8, expect_some: bool }{
        .{
            .src =
            \\---- MODULE Untyped ----
            \\EXTENDS Integers
            \\VARIABLE x
            \\Init == x = 0
            \\Next == x' = x + 1
            \\====
            ,
            .expect_some = false,
        },
        .{
            .src =
            \\---- MODULE TypedErr ----
            \\EXTENDS Integers
            \\\* @type: Int;
            \\VARIABLE x
            \\Init == x = "oops"
            \\Next == x' = x
            \\====
            ,
            .expect_some = false,
        },
        .{
            .src =
            \\---- MODULE TypedStrOnly ----
            \\EXTENDS Integers
            \\VARIABLE x
            \\Init == x = "@type: Int;"
            \\Next == UNCHANGED x
            \\====
            ,
            .expect_some = false,
        },
        .{
            .src =
            \\---- MODULE TypedOk ----
            \\EXTENDS Integers
            \\VARIABLES
            \\  \* @type: Bool;
            \\  flag,
            \\  \* @type: Int;
            \\  cnt,
            \\  \* @type: { a: Int, b: Bool };
            \\  rec
            \\Init == flag = TRUE /\ cnt = 0 /\ rec = [a |-> 0, b |-> FALSE]
            \\Next == flag' = ~flag /\ cnt' = cnt + 1 /\ rec' = [rec EXCEPT !.a = @ + 1]
            \\====
            ,
            .expect_some = true,
        },
    };
    for (cases) |c| {
        var spec: test_support.ParsedSpec = undefined;
        try spec.init_loaded_in_place(gpa, c.src, "");
        defer spec.deinit(gpa);
        const mod_ids = [_]@TypeOf(spec.root){spec.root};
        const mod_srcs = [_][]const u8{c.src};
        var hints_opt = try typecheck.infer_var_types(
            gpa,
            &spec.strings,
            &spec.store,
            &mod_ids,
            &mod_srcs,
            spec.root,
        );
        defer if (hints_opt) |*h| h.deinit(gpa);
        try testing.expectEqual(c.expect_some, hints_opt != null);
        if (hints_opt) |*h| {
            const flag_id = spec.strings.lookup("flag").?;
            const cnt_id = spec.strings.lookup("cnt").?;
            const rec_id = spec.strings.lookup("rec").?;
            try testing.expectEqual(
                typecheck.GpuDomKindHint.boolean,
                h.gpu_dom_kind_hint(flag_id).?,
            );
            try testing.expectEqual(
                typecheck.GpuDomKindHint.integer,
                h.gpu_dom_kind_hint(cnt_id).?,
            );
            try testing.expectEqual(
                typecheck.GpuDomKindHint.record,
                h.gpu_dom_kind_hint(rec_id).?,
            );
            try testing.expectEqual(@as(usize, 2), h.closed_record_fields(rec_id).?.len);
        }
    }
}

test "typecheck: TypedHints sharpen and conflict-bail in symbolic_infer and btor2_fallback" {
    const gpa = testing.allocator;

    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

    // Matching hints sharpen symbolic_infer and leave TypeOK ranges intact in btor2_fallback.
    const ok_src =
        \\---- MODULE HintOk ----
        \\EXTENDS Integers
        \\VARIABLES
        \\  \* @type: Bool;
        \\  flag,
        \\  \* @type: Int;
        \\  x,
        \\  \* @type: { a: Int, b: Bool };
        \\  rec
        \\TypeOK == flag \in BOOLEAN /\ x \in 0..5 /\ rec \in [a: 0..2, b: BOOLEAN]
        \\Init == flag = TRUE /\ x = 0 /\ rec = [a |-> 0, b |-> FALSE]
        \\Next == flag' = ~flag /\ x' = (IF x < 5 THEN x + 1 ELSE 0) /\ rec' = rec
        \\====
    ;
    var ok_spec: test_support.ParsedSpec = undefined;
    try ok_spec.init_loaded_in_place(gpa, ok_src, cfg);
    defer ok_spec.deinit(gpa);
    var ok_env: eval.ModelEnv = undefined;
    try eval.ModelEnv.init_in_place_symbolic(
        &ok_env,
        gpa,
        &ok_spec.strings,
        &ok_spec.store,
        ok_spec.root,
        &ok_spec.cfg,
        null,
        testing.io,
        null,
    );
    defer ok_env.deinit();
    const ok_mids = [_]@TypeOf(ok_spec.root){ok_spec.root};
    const ok_srcs = [_][]const u8{ok_src};
    var ok_hints = (try typecheck.infer_var_types(
        gpa,
        &ok_spec.strings,
        &ok_spec.store,
        &ok_mids,
        &ok_srcs,
        ok_spec.root,
    )).?;
    defer ok_hints.deinit(gpa);
    var ok_rt: symbolic_schema.CoreRuntime = .{};
    defer ok_rt.deinit(gpa);
    const ok_model = try core_desugar.desugar_model_opts(gpa, &ok_env, .{});
    try ok_rt.init_with_model(gpa, ok_model, ok_env.strings);
    var ok_enums: symbolic_schema.EnumTable = .{};
    defer ok_enums.deinit(gpa);
    var ok_schemas: symbolic_schema.SchemaPool = .{};
    defer ok_schemas.deinit(gpa);
    const inferred = try symbolic_infer.infer_var_schemas(
        gpa,
        &ok_rt.model,
        &ok_rt.groups,
        ok_rt.pool.?,
        &ok_rt.std_ctx,
        &ok_enums,
        &ok_schemas,
        &.{},
        &ok_hints,
    );
    defer gpa.free(inferred);
    try testing.expectEqual(@as(usize, 3), inferred.len);
    var flag_i: usize = 0;
    var x_i: usize = 0;
    var rec_i: usize = 0;
    for (ok_rt.model.var_names, 0..) |vn, idx| {
        const s = ok_env.strings.get(vn);
        if (std.mem.eql(u8, s, "flag")) flag_i = idx;
        if (std.mem.eql(u8, s, "x")) x_i = idx;
        if (std.mem.eql(u8, s, "rec")) rec_i = idx;
    }
    try testing.expectEqual(
        symbolic_schema.SchemaKind.bool_t,
        ok_schemas.nodes.items[inferred[flag_i]].kind,
    );
    try testing.expectEqual(
        symbolic_schema.SchemaKind.record,
        ok_schemas.nodes.items[inferred[rec_i]].kind,
    );
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const bs = try btor2_fallback.fallback_infer_schema(
        arena.allocator(),
        &ok_rt.model,
        ok_rt.pool.?,
        &ok_rt.std_ctx,
        ok_env.strings,
        &ok_hints,
    );
    try testing.expectEqual(@as(i32, 0), bs.vars[x_i].scalar.lo);
    try testing.expectEqual(@as(i32, 5), bs.vars[x_i].scalar.hi);

    // Conflicting Bool hint on Int variable x must bail with Unsupported.
    const x_sid = ok_spec.strings.lookup("x").?;
    var synth_ts: typecheck.TypeStore = .{};
    const bool_tid = try synth_ts.add(gpa, .bool_t);
    const vn = try gpa.alloc(@TypeOf(x_sid), 1);
    vn[0] = x_sid;
    const vt = try gpa.alloc(typecheck.TypeId, 1);
    vt[0] = bool_tid;
    var conflict_hints: typecheck.TypedHints = .{
        .ts = synth_ts,
        .var_names = vn,
        .var_type_ids = vt,
    };
    defer conflict_hints.deinit(gpa);
    var bad_enums: symbolic_schema.EnumTable = .{};
    defer bad_enums.deinit(gpa);
    var bad_schemas: symbolic_schema.SchemaPool = .{};
    defer bad_schemas.deinit(gpa);
    try testing.expectError(
        error.Unsupported,
        symbolic_infer.infer_var_schemas(
            gpa,
            &ok_rt.model,
            &ok_rt.groups,
            ok_rt.pool.?,
            &ok_rt.std_ctx,
            &bad_enums,
            &bad_schemas,
            &.{},
            &conflict_hints,
        ),
    );
    try testing.expectError(
        error.Unsupported,
        btor2_fallback.fallback_infer_schema(
            arena.allocator(),
            &ok_rt.model,
            ok_rt.pool.?,
            &ok_rt.std_ctx,
            ok_env.strings,
            &conflict_hints,
        ),
    );
}

test "typecheck: TypedHints never fabricate domains or mask conflicts (A-T440b)" {
    const gpa = testing.allocator;

    const adv_cases = [_]struct { src: []const u8, cfg: []const u8 }{
        .{
            .src =
            \\---- MODULE Adv1b ----
            \\EXTENDS Integers
            \\CONSTANT K
            \\\* @type: Bool;
            \\VARIABLE x
            \\Init == TRUE
            \\Next == UNCHANGED x
            \\Inv == x /= K
            \\====
            ,
            .cfg = "CONSTANT K = 5\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        },
        .{
            .src =
            \\---- MODULE Adv1c ----
            \\EXTENDS Integers
            \\CONSTANT K
            \\\* @type: Bool;
            \\VARIABLE x
            \\Init == x /= K
            \\Next == UNCHANGED x
            \\Inv == x \in BOOLEAN
            \\====
            ,
            .cfg = "CONSTANT K = 5\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        },
        .{
            .src =
            \\---- MODULE Adv15 ----
            \\EXTENDS Integers
            \\CONSTANT K
            \\\* @type: Bool;
            \\VARIABLE x
            \\VARIABLE y
            \\Init == y = 0
            \\Next == x' = x /\ y' = y + 1
            \\Inv == x /= K
            \\====
            ,
            .cfg = "CONSTANT K = 5\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        },
    };
    for (adv_cases) |c| {
        var sp: test_support.ParsedSpec = undefined;
        try sp.init_loaded_in_place(gpa, c.src, c.cfg);
        defer sp.deinit(gpa);
        var env: eval.ModelEnv = undefined;
        try eval.ModelEnv.init_in_place_symbolic(
            &env,
            gpa,
            &sp.strings,
            &sp.store,
            sp.root,
            &sp.cfg,
            null,
            testing.io,
            null,
        );
        defer env.deinit();
        const mids = [_]@TypeOf(sp.root){sp.root};
        const srcs = [_][]const u8{c.src};
        var th = (try typecheck.infer_var_types(
            gpa,
            &sp.strings,
            &sp.store,
            &mids,
            &srcs,
            sp.root,
        )).?;
        defer th.deinit(gpa);
        var rt: symbolic_schema.CoreRuntime = .{};
        defer rt.deinit(gpa);
        try rt.init_with_model(
            gpa,
            try core_desugar.desugar_model_opts(gpa, &env, .{}),
            env.strings,
        );
        var enums: symbolic_schema.EnumTable = .{};
        defer enums.deinit(gpa);
        var schemas: symbolic_schema.SchemaPool = .{};
        defer schemas.deinit(gpa);
        try testing.expectError(
            error.Unsupported,
            symbolic_infer.infer_var_schemas(
                gpa,
                &rt.model,
                &rt.groups,
                rt.pool.?,
                &rt.std_ctx,
                &enums,
                &schemas,
                &.{},
                &th,
            ),
        );
    }

    // btor2_fallback: Int hint on enum var and hint-only Bool on unconstrained var must bail.
    const fb_cases = [_]struct { src: []const u8, ty: typecheck.TypeNode }{
        .{
            .src =
            \\---- MODULE FbIntEnum ----
            \\EXTENDS Integers
            \\VARIABLES x, y
            \\Init == x = "a" /\ y = 0
            \\Next == x' = "a" /\ y' = y + 1
            \\====
            ,
            .ty = .int,
        },
        .{
            .src =
            \\---- MODULE FbBoolUnconst ----
            \\EXTENDS Integers
            \\VARIABLES x, y
            \\Init == y = 0
            \\Next == x' = x /\ y' = y + 1
            \\====
            ,
            .ty = .bool_t,
        },
    };
    const fb_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    for (fb_cases) |fc| {
        var sp: test_support.ParsedSpec = undefined;
        try sp.init_loaded_in_place(gpa, fc.src, fb_cfg);
        defer sp.deinit(gpa);
        var env: eval.ModelEnv = undefined;
        try eval.ModelEnv.init_in_place_symbolic(
            &env,
            gpa,
            &sp.strings,
            &sp.store,
            sp.root,
            &sp.cfg,
            null,
            testing.io,
            null,
        );
        defer env.deinit();
        var rt: symbolic_schema.CoreRuntime = .{};
        defer rt.deinit(gpa);
        try rt.init_with_model(
            gpa,
            try core_desugar.desugar_model_opts(gpa, &env, .{}),
            env.strings,
        );
        var ts: typecheck.TypeStore = .{};
        const tid = try ts.add(gpa, fc.ty);
        const vn = try gpa.alloc(@TypeOf(sp.strings.lookup("x").?), 1);
        vn[0] = sp.strings.lookup("x").?;
        const vt = try gpa.alloc(typecheck.TypeId, 1);
        vt[0] = tid;
        var hints: typecheck.TypedHints = .{ .ts = ts, .var_names = vn, .var_type_ids = vt };
        defer hints.deinit(gpa);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        try testing.expectError(
            error.Unsupported,
            btor2_fallback.fallback_infer_schema(
                arena.allocator(),
                &rt.model,
                rt.pool.?,
                &rt.std_ctx,
                env.strings,
                &hints,
            ),
        );
    }
}
