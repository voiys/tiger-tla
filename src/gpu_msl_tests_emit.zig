//! Unit tests for `gpu_msl.zig` (MSL 3.1 / CUDA C++ kernel emission).

const gpu_ir = @import("gpu_ir.zig");
const gpu_msl = @import("gpu_msl.zig");
const std = @import("std");
const assert = std.debug.assert;

fn try_lower_spec(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec_path: []const u8,
) !?gpu_ir.GpuProgram {
    assert(spec_path.len > 0);
    std.Io.Dir.cwd().access(io, spec_path, .{}) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_file(gpa, io, spec_path, null, &.{});
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    return try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
}

test "gpu_msl: emits complete MSL 3.1 and CUDA C++ kernels for example specs" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const specs = [_][]const u8{
        "examples/tlaplus-examples/transaction_commit/TCommit.tla",
        "examples/tlaplus-examples/transaction_commit/TwoPhase.tla",
        "examples/tlaplus-examples/transaction_commit/PaxosCommit.tla",
        "examples/tlaplus-examples/lamport_mutex/MCLamportMutex.tla",
        "examples/tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.tla",
        "examples/fast-suite/Commit/Commit.tla",
        "examples/fast-suite/Pipeline36/Pipeline36.tla",
        "examples/fast-suite/Queue/Queue.tla",
        "examples/fast-suite/GameOfLife/GameOfLife.tla",
        "examples/fast-suite/Philosophers/Philosophers.tla",
    };
    for (specs) |spec_path| {
        var prog = (try try_lower_spec(gpa, io, spec_path)) orelse continue;
        defer prog.deinit(gpa);

        const msl_src = try gpu_msl.emit_kernel(gpa, &prog, .msl);
        defer gpa.free(msl_src);
        try testing.expect(std.mem.indexOf(u8, msl_src, "#include <metal_stdlib>") != null);
        try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void bfs_step(") != null);
        try testing.expect(std.mem.indexOf(u8, msl_src, "threadgroup StateWord tg_stage") != null);
        try testing.expect(std.mem.indexOf(
            u8,
            msl_src,
            "atomic_compare_exchange_weak_explicit",
        ) != null);

        const cuda_src = try gpu_msl.emit_kernel(gpa, &prog, .cuda);
        defer gpa.free(cuda_src);
        try testing.expect(std.mem.indexOf(
            u8,
            cuda_src,
            "extern \"C\" __global__ void bfs_step(",
        ) != null);
        try testing.expect(std.mem.indexOf(u8, cuda_src, "__shared__ StateWord tg_stage") != null);
        try testing.expect(std.mem.indexOf(u8, cuda_src, "atomicCAS") != null);
    }
}

test "gpu_msl: dense bitmap, hash rehash kernels, and noinline VM emitted per visited mode" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const specs = [_][]const u8{
        "examples/tlaplus-examples/transaction_commit/TCommit.tla",
        "examples/fast-suite/Commit/Commit.tla",
        "examples/tlaplus-examples/lamport_mutex/MCLamportMutex.tla",
    };
    for (specs) |spec_path| {
        var prog = (try try_lower_spec(gpa, io, spec_path)) orelse continue;
        defer prog.deinit(gpa);
        const hash_src = try gpu_msl.emit_kernel_mode(gpa, &prog, .msl, .hash);
        defer gpa.free(hash_src);
        try testing.expect(std.mem.indexOf(u8, hash_src, "visited=hash") != null);
        try testing.expect(std.mem.indexOf(u8, hash_src, "kernel void rehash_table(") != null);
        if (prog.hash_layout.strategy != .exact_u32) {
            try testing.expect(std.mem.indexOf(u8, hash_src, "load_slot_msl(old_slots") != null);
        }
        if (prog.actions.len > 0) {
            const ni = "__attribute__((noinline)) static void vm_exec_action(";
            const da = "exec_act_0(";
            const has_act = std.mem.indexOf(u8, hash_src, ni) != null or
                std.mem.indexOf(u8, hash_src, da) != null;
            try testing.expect(has_act);
        }
        if (!gpu_ir.dense_visited_eligible(&prog)) continue;
        const auto_src = try gpu_msl.emit_kernel(gpa, &prog, .msl);
        defer gpa.free(auto_src);
        try testing.expect(std.mem.indexOf(u8, auto_src, "visited=dense_bitmap") != null);
        const fetch_or = "atomic_fetch_or_explicit(word, bit";
        try testing.expect(std.mem.indexOf(u8, auto_src, fetch_or) != null);
        try testing.expect(std.mem.indexOf(u8, auto_src, "kernel void rehash_table(") == null);
        const cuda_src = try gpu_msl.emit_kernel(gpa, &prog, .cuda);
        defer gpa.free(cuda_src);
        try testing.expect(std.mem.indexOf(u8, cuda_src, "atomicOr(&vis[k >> 5u], bit)") != null);
    }
}

test "gpu_msl: record_violation and exact visited_insert retry weak CAS on expected value" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla_src =
        \\---- MODULE MslRetrySpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x' = (x + 1) % 4
        \\Inv == x < 3
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    const msl_src = try gpu_msl.emit_kernel_mode(gpa, &prog, .msl, .hash);
    defer gpa.free(msl_src);

    const rv_hdr = "void record_violation(";
    const rv_start = std.mem.indexOf(u8, msl_src, rv_hdr) orelse return error.TestUnexpectedResult;
    const rv_end_rel = std.mem.indexOf(u8, msl_src[rv_start..], "\n}\n") orelse
        return error.TestUnexpectedResult;
    const rv_fn = msl_src[rv_start .. rv_start + rv_end_rel];
    const retry_pos = std.mem.indexOf(u8, rv_fn, "while (exp == 0u") orelse
        return error.TestUnexpectedResult;
    const cas_pos = std.mem.indexOf(
        u8,
        rv_fn,
        "atomic_compare_exchange_weak_explicit(",
    ) orelse return error.TestUnexpectedResult;
    try testing.expect(retry_pos < cas_pos);
    try testing.expect(std.mem.indexOf(u8, rv_fn, "violation_flag, &exp, kind") != null);
    try testing.expect(std.mem.indexOf(u8, rv_fn, "tries <") != null);

    const vi_hdr = "int visited_insert(";
    const vi_start = std.mem.indexOf(u8, msl_src, vi_hdr) orelse return error.TestUnexpectedResult;
    const vi_end_rel = std.mem.indexOf(u8, msl_src[vi_start..], "\n}\n") orelse
        return error.TestUnexpectedResult;
    const vi_fn = msl_src[vi_start .. vi_start + vi_end_rel];
    try testing.expect(std.mem.indexOf(u8, vi_fn, "while (exp == 0xFFFFFFFFu") != null);
    try testing.expect(std.mem.indexOf(u8, vi_fn, "if (exp == 0xFFFFFFFFu) continue;") == null);
}

fn emit_hash_src_for_test(
    gpa: std.mem.Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src: []const u8,
    target: gpu_msl.Target,
) ![]u8 {
    std.debug.assert(tla_src.len > 0);
    std.debug.assert(cfg_src.len > 0);
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    return gpu_msl.emit_kernel_mode(gpa, &prog, target, .hash);
}

test "gpu_msl: div/mod zero, i32 overflow, and tri-state predicate bail emit TTLA_VIOL_BAIL" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const tla_src =
        \\---- MODULE DivZeroBailSpec ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\BadInv == (1 \div x) = 1
        \\BadCon == (x % (x - x)) = 0
        \\====
    ;
    const cfg_src =
        \\INIT Init
        \\NEXT Next
        \\CONSTRAINT BadCon
        \\INVARIANT TypeOK
        \\INVARIANT BadInv
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    const msl_src = try emit_hash_src_for_test(gpa, testing.io, tla_src, cfg_src, .msl);
    defer gpa.free(msl_src);

    // Checked i32 narrowing & overflow helpers emitted and used by direct value/action ops.
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_as_i32(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_fit_i32(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "vm_fit_i32((i64)l - (i64)r, s") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "vm_div_floor((i64)l, (i64)r)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "vm_mod_euclid((i64)l, (i64)r)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "(i32)(l + r)") == null);

    // Tri-state predicate returns (-1 = bail, 0 = false, 1 = true) propagate to TTLA_VIOL_BAIL.
    try testing.expect(std.mem.indexOf(u8, msl_src, "int check_constraint_direct(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "int inv_direct_0(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "int check_constraints(StateWord s)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "int eval_invariant(StateWord s,") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "int check_all_invariants(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "int check_implied_actions(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "if (con_rc < 0)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "if (inv_rc < 0)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "TTLA_VIOL_BAIL") != null);

    // Direct value compilation drops both vm_eval_value and K_OPS when unused.
    try testing.expect(std.mem.indexOf(u8, msl_src, "vm_eval_value(") == null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "K_OPS[") == null);
}

test "gpu_msl: direct-emits quantified/branching invariants and implied actions without K_OPS" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const tla_src =
        \\---- MODULE DirectValSpec ----
        \\EXTENDS Naturals
        \\VARIABLES f, x
        \\TypeOK == f \in [1..3 -> 0..3] /\ x \in 0..3
        \\Init == f = [i \in 1..3 |-> 0] /\ x = 0
        \\Next == /\ \E i \in 1..3 : f' = [f EXCEPT ![i] = (@ + 1) % 4]
        \\        /\ x' = (x + 1) % 4
        \\Inv == (f[1] + f[2] <= 6) /\ (x = 0 \/ f[3] <= 3)
        \\Monotone == [][x' + x >= 0]_<<f, x>>
        \\====
    ;
    const cfg_src =
        \\INIT Init
        \\NEXT Next
        \\INVARIANTS TypeOK Inv
        \\PROPERTY Monotone
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    const msl_src = try emit_hash_src_for_test(gpa, testing.io, tla_src, cfg_src, .msl);
    defer gpa.free(msl_src);
    try testing.expect(std.mem.indexOf(u8, msl_src, "int inv_direct_0(StateWord cur)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "int implied_act_direct_0(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "vm_eval_value(") == null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "K_OPS[") == null);
}

test "gpu_msl: MSL SIMD-group ballot compaction, indirect commit kernels, and CUDA wide spin bail" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const tla_src =
        \\---- MODULE WideCompactSpec ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d, e, f, g
        \\TypeOK == /\ a \in 0..1023 /\ b \in 0..1023 /\ c \in 0..1023
        \\          /\ d \in 0..1023 /\ e \in 0..1023 /\ f \in 0..1023 /\ g \in 0..1023
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0 /\ e = 0 /\ f = 0 /\ g = 0
        \\Next ==
        \\  \/ (a < 15 /\ a' = a + 1 /\ UNCHANGED <<b, c, d, e, f, g>>)
        \\  \/ (b < 15 /\ b' = b + 1 /\ UNCHANGED <<a, c, d, e, f, g>>)
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    const msl_src = try emit_hash_src_for_test(gpa, testing.io, tla_src, cfg_src, .msl);
    defer gpa.free(msl_src);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_ballot(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_prefix_exclusive_sum(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_is_first()") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_broadcast_first(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_sum(local_gen)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_alloc_tg(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_alloc_dev(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void commit_claim_indirect(") != null);
    try testing.expect(
        std.mem.indexOf(u8, msl_src, "kernel void commit_finalize_indirect(") != null,
    );
    try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void commit_step_indirect(") != null);

    // CUDA wide table: coherent slot helpers and clean -1 bail on 4096-spin timeout.
    const cuda_src = try emit_hash_src_for_test(gpa, testing.io, tla_src, cfg_src, .cuda);
    defer gpa.free(cuda_src);
    try testing.expect(std.mem.indexOf(u8, cuda_src, "store_slot_cuda(") != null);
    try testing.expect(std.mem.indexOf(u8, cuda_src, "eql_slot_cuda(") != null);
    const spin_bail = "if ((cur & 3ULL) == 1ULL) return -1;";
    try testing.expect(std.mem.indexOf(u8, cuda_src, spin_bail) != null);
}

test "gpu_msl: asgn conflict/patch checks, unassigned next-reads, and indirect distinct count" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const direct_tla =
        \\---- MODULE MslAsgnDirect ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x' = 1 /\ UNCHANGED x /\ y' = 1)
        \\  \/ (x' = 1 /\ x' = 2 /\ y' = y)
        \\  \/ (y' = x' /\ x' = 1)
        \\  \/ (x' = 0 /\ y' = 0)
        \\====
    ;
    const vm_tla =
        \\---- MODULE MslAsgnVm ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 1
        \\Next == (\A i \in 0..y : i >= 0) /\ x' = (IF y = 1 THEN 1 ELSE 0)
        \\     /\ UNCHANGED x /\ y' = 1
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

    // Direct action path: helpers always emitted, overlapping writes & unassigned next-reads
    // checked, and bfs_advance_indirect adds final-wave distinct states before violation exit.
    {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, io, direct_tla, cfg_src);
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);

        const msl_src = try gpu_msl.emit_kernel_mode(gpa, &prog, .msl, .dense_bitmap);
        defer gpa.free(msl_src);
        try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_write_range(") != null);
        try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_write_mask(") != null);
        try testing.expect(std.mem.indexOf(u8, msl_src, "if (get_field(asgn,") != null);

        // Synthetic overlapping writes in direct IR must still emit both write conflict guards.
        const Field = @FieldType(gpu_ir.GpuOp, "assign_field");
        const xf: Field = .{
            .offset = prog.vars[0].offset,
            .width = @intCast(prog.vars[0].width),
            .max_code = 2,
            .int_base = 0,
        };
        const yf: Field = .{
            .offset = prog.vars[1].offset,
            .width = @intCast(prog.vars[1].width),
            .max_code = 2,
            .int_base = 0,
        };
        const xmask = gpu_ir.word_set_field(
            prog.word_kind,
            gpu_ir.word_zero,
            xf.offset,
            xf.width,
            (@as(u64, 1) << @intCast(xf.width)) - 1,
        );
        const conflict_ops = [_]gpu_ir.GpuOp{
            .{ .push = 1 },
            .{ .assign_field = xf },
            .{ .unchanged = xmask },
            .{ .push = 1 },
            .{ .assign_field = yf },
            .emit_state,
            .{ .push = 1 },
            .{ .assign_field = xf },
            .{ .push = 2 },
            .{ .assign_field = xf },
            .{ .push = 0 },
            .{ .assign_field = yf },
            .emit_state,
        };
        const conflict_acts = [_]gpu_ir.GpuAction{
            .{ .ops = .{ .start = 0, .len = 6 }, .action_id = 0 },
            .{ .ops = .{ .start = 6, .len = 7 }, .action_id = 1 },
        };
        var cprog = prog;
        cprog.ops = &conflict_ops;
        cprog.actions = &conflict_acts;
        cprog.delta_rules = &.{};
        cprog.bit_rules = &.{};
        cprog.invariants = &.{};
        cprog.action_inv_indices = &.{};
        cprog.constraints = null;
        cprog.constraints_fast = null;
        cprog.state_domain = null;
        const c_msl = try gpu_msl.emit_kernel_mode(gpa, &cprog, .msl, .dense_bitmap);
        defer gpa.free(c_msl);
        try testing.expect(
            std.mem.indexOf(u8, c_msl, "if (!vm_write_mask(st, asgn, cur,") != null,
        );
        try testing.expect(std.mem.indexOf(u8, c_msl, "if (!vm_write_range(st, asgn,") != null);

        // Moderate #2: dist += (u64)add runs before early violation exit in bfs_advance_indirect.
        const adv_hdr = "kernel void bfs_advance_indirect(";
        const adv_start = std.mem.indexOf(u8, msl_src, adv_hdr) orelse
            return error.TestUnexpectedResult;
        const adv_fn = msl_src[adv_start..];
        const add_pos = std.mem.indexOf(u8, adv_fn, "dist += (u64)add;") orelse
            return error.TestUnexpectedResult;
        const viol_pos = std.mem.indexOf(u8, adv_fn, "if (v != 0u)") orelse
            return error.TestUnexpectedResult;
        try testing.expect(add_pos < viol_pos);
    }

    // VM interpreter path (`uses_loops && uses_jumps` forces `vm_exec_action`).
    {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, io, vm_tla, cfg_src);
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);

        const msl_src = try gpu_msl.emit_kernel_mode(gpa, &prog, .msl, .hash);
        defer gpa.free(msl_src);
        const vm_hdr = "void vm_exec_action(";
        const vm_start = std.mem.indexOf(u8, msl_src, vm_hdr) orelse
            return error.TestUnexpectedResult;
        const vm_fn = msl_src[vm_start..];
        try testing.expect(std.mem.indexOf(u8, vm_fn, "!vm_write_range(st, asgn,") != null);
        try testing.expect(std.mem.indexOf(u8, vm_fn, "!vm_write_mask(st, asgn, cur,") != null);
        try testing.expect(std.mem.indexOf(u8, vm_fn, "!test_bit(asgn, op.u16_a)") != null);
        try testing.expect(std.mem.indexOf(u8, vm_fn, "get_field(asgn, op.u16_a,") != null);
    }
}

test "gpu_msl: OP_SEQ_* helpers emit bounds checks, dense fast path, and indirect BFS" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla_src =
        \\---- MODULE SeqOpsMsl ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, last
        \\TypeOK == /\ q \in Seq(1..3) /\ Len(q) <= 4 /\ last \in 0..3
        \\Init == q = <<>> /\ last = 0
        \\Enq == \E v \in 1..3 : /\ Len(q) < 4
        \\                       /\ ~(\E i \in 1..Len(q) : q[i] = v)
        \\                       /\ q' = Append(q, v)
        \\                       /\ last' = last
        \\Deq == Len(q) > 0 /\ last' = Head(q) /\ q' = Tail(q)
        \\Copy == q' = q /\ last' = last
        \\Next == Enq \/ Deq \/ Copy
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.sequences.len > 0);
    const msl_src = try gpu_msl.emit_kernel(gpa, &prog, .msl);
    defer gpa.free(msl_src);
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_seq_read(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_seq_write(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_write_range(") != null);
    const rd_bnd = "if (l > (u64)sq.len_max) return false;";
    const wr_bnd = "if (l >= (u32)dst.len_max) return false;";
    try testing.expect(std.mem.indexOf(u8, msl_src, rd_bnd) != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, wr_bnd) != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool dense_ok =") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void bfs_step_indirect(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void bfs_advance_indirect(") != null);
}

test "gpu_msl: TCommit collapses bipartite patterns to SWAR and direct-compiles actions" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const spec_path = "examples/tlaplus-examples/transaction_commit/TCommit.tla";
    std.Io.Dir.cwd().access(io, spec_path, .{}) catch return error.SkipZigTest;
    const tla_src = try std.Io.Dir.cwd().readFileAlloc(io, spec_path, gpa, .limited(256 * 1024));
    defer gpa.free(tla_src);
    const cfg_src =
        \\CONSTANT RM = {r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12}
        \\INIT TCInit
        \\NEXT TCNext
        \\INVARIANTS TCTypeOK TCConsistent
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    const msl_src = try gpu_msl.emit_kernel(gpa, &prog, .msl);
    defer gpa.free(msl_src);
    try testing.expect(std.mem.indexOf(u8, msl_src, "K_PATTERN_MASKS") == null);
    try testing.expect(
        std.mem.indexOf(u8, msl_src, "exec_act_0(") != null or
            std.mem.indexOf(u8, msl_src, "eval_delta_0(") != null,
    );
    try testing.expect(std.mem.indexOf(u8, msl_src, "K_OPS[") == null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "vm_exec_action(") == null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void bfs_step_indirect(") != null);
}

test "gpu_msl: CUDA/HIP emits seed_visited, rehash_table, quotient_u32, and trace_parents" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla_src =
        \\---- MODULE HipEmitSpec ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..1048575 /\ y \in 0..1048575
        \\Init == x = 0 /\ y = 0
        \\Next == x' = (x + 1) % 1048576 /\ y' = (y + 1) % 1048576
        \\Inv == x <= 1048575
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expectEqual(gpu_ir.WordKind.w64, prog.word_kind);

    const quot_src = try gpu_msl.emit_kernel_mode(gpa, &prog, .cuda, .quotient_u32);
    defer gpa.free(quot_src);
    try testing.expect(std.mem.indexOf(u8, quot_src, "__HIPCC_RTC__") != null);
    try testing.expect(std.mem.indexOf(u8, quot_src, "void seed_visited(") != null);
    try testing.expect(std.mem.indexOf(u8, quot_src, "void rehash_table(") != null);
    try testing.expect(std.mem.indexOf(u8, quot_src, "u32* visited_primary") != null);
    try testing.expect(std.mem.indexOf(u8, quot_src, "mix_quot(") != null);

    const trace_src = try gpu_msl.emit_kernel_trace_mode(gpa, &prog, .cuda, .hash);
    defer gpa.free(trace_src);
    try testing.expect(std.mem.indexOf(u8, trace_src, "2u * TTLA_TG_STAGE_CAP") != null);
    const parent_wr = "frontier_out[gpos * 2u + 1u] = cur";
    const prim_u64 = "unsigned long long* visited_primary";
    try testing.expect(std.mem.indexOf(u8, trace_src, parent_wr) != null);
    try testing.expect(std.mem.indexOf(u8, trace_src, prim_u64) != null);
}
