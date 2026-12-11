//! AOT Tier 1: lowers a `gpu_ir.GpuProgram` into one freestanding C99 translation unit.
//!
//! The emitted module mirrors `gpu_sim.zig` op for op: every `Bail` of the simulator becomes a
//! `ST_BAIL` return (the host then falls back to the default engine). Stack-machine tapes are
//! compiled with statically known stack heights into named C locals, forward jumps into gotos,
//! and loops into explicit frames, so `cc -O3` can register-allocate and specialize them.
//!
//! The module has no libc, no writable globals, and no relocations: on Linux `ttla` loads it
//! with `std.DynLib` (the minimal ELF loader). Threads and memory belong to the host.
const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;

/// Bumped whenever the C ABI (structs, entry points, status codes) changes.
pub const abi_version: u32 = 5;
/// Upper bound of fresh successors per expanded state (a larger fan-out bails to the default).
pub const max_fresh: u32 = 4096;
/// Outdegree histogram length (degrees `0..max_fresh`).
pub const deg_cap: u32 = max_fresh + 1;
/// Distinct-state reservation granule (also the per-state headroom a worker must hold).
pub const reserve_block: u32 = max_fresh;

pub const status_done: i32 = 0;
pub const status_grow: i32 = 1;
pub const status_out_full: i32 = 2;
pub const status_stopped: i32 = 3;
pub const status_violation: i32 = 4;
pub const status_bail: i32 = 5;

pub const viol_invariant: u32 = 1;
pub const viol_deadlock: u32 = 2;
pub const viol_implied: u32 = 6;

pub const Error = error{ Unsupported, OutOfMemory, WriteFailed };

pub const Emitted = struct {
    source: []u8,
    lanes: u32,
    reason: []const u8,
};

pub const Decline = struct {
    reason: []const u8 = "",
};

/// Emits the full C module for `prog`. `error.Unsupported` sets `decline.reason`.
pub fn emit(gpa: Allocator, prog: *const GpuProgram, decline: *Decline) Error![]u8 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    if (prog.view != null or prog.symmetry != null) {
        decline.reason = "VIEW/SYMMETRY canonicalization is not compiled by the AOT tier";
        return error.Unsupported;
    }
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    var em: Emitter = .{
        .gpa = gpa,
        .prog = prog,
        .w = &aw.writer,
        .lanes = gpu_ir.kind_lanes(prog.word_kind),
        .decline = decline,
    };
    try em.emit_module();
    const out = try aw.toOwnedSlice();
    assert(out.len > c_prelude.len);
    return out;
}

const Emitter = struct {
    gpa: Allocator,
    prog: *const GpuProgram,
    w: *std.Io.Writer,
    lanes: u32,
    decline: *Decline,
    lut_id: u32 = 0,

    fn unsupported(self: *Emitter, reason: []const u8) Error {
        assert(reason.len > 0);
        assert(self.lanes >= 1);
        self.decline.reason = reason;
        return error.Unsupported;
    }

    fn emit_module(self: *Emitter) Error!void {
        const prog = self.prog;
        assert(self.lanes >= 1 and self.lanes <= 8);
        assert(prog.total_bits > 0 or prog.vars.len > 0);
        try self.w.print(
            "/* ttla AOT Tier-1 module: {s} ({d} bits, {d} lanes). Generated; do not edit. */\n",
            .{ prog.spec_name, prog.total_bits, self.lanes },
        );
        try self.w.print("#define AOT_LANES {d}u\n#define AOT_TB {d}u\n#define AOT_KB {d}u\n", .{
            self.lanes, prog.total_bits, gpu_ir.kind_bits(prog.word_kind),
        });
        try self.w.print("#define AOT_ABI {d}u\n#define AOT_MAX_FRESH {d}u\n", .{
            abi_version, max_fresh,
        });
        try self.w.print("#define AOT_DEG_CAP {d}u\n#define AOT_BLOCK {d}u\n", .{
            deg_cap, reserve_block,
        });
        try self.w.print("#define AOT_REQ 0x{x}ull\n#define AOT_TRUSTED {d}\n", .{
            prog.required_assignments, @intFromBool(prog.trusted_domains),
        });
        try self.w.writeAll(c_prelude);
        try self.w.writeAll("static const u64 AOT_SMASK[L] = ");
        try self.word_init(prog.state_mask);
        try self.w.writeAll(";\n");
        try self.w.writeAll(c_candidates);
        try self.emit_fast_preds();
        try self.emit_pred_tapes();
        try self.emit_checks();
        try self.emit_rules();
        try self.emit_actions();
        try self.emit_expand();
        try self.w.writeAll(c_epilogue);
    }

    fn word_init(self: *Emitter, v: WordVal) Error!void {
        assert(self.lanes <= v.len);
        assert(self.lanes >= 1);
        try self.w.writeAll("{");
        for (0..self.lanes) |i| {
            if (i > 0) try self.w.writeAll(", ");
            try self.w.print("0x{x}ull", .{v[i]});
        }
        try self.w.writeAll("}");
    }

    /// A C99 compound literal holding one state word.
    fn word_lit(self: *Emitter, v: WordVal) Error!void {
        assert(self.lanes <= v.len);
        assert(self.lanes >= 1);
        try self.w.writeAll("((const u64[L])");
        try self.word_init(v);
        try self.w.writeAll(")");
    }

    fn print_i32(self: *Emitter, v: i32) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        if (v == std.math.minInt(i32)) return self.w.writeAll("(-2147483647 - 1)");
        try self.w.print("{d}", .{v});
    }

    /// `hb, base` arguments of the C field helpers.
    fn base_args(self: *Emitter, f: ir.Field) Error!void {
        assert(f.width <= 64);
        assert(self.lanes >= 1);
        if (f.int_base) |b| {
            try self.w.writeAll("1, ");
            return self.print_i32(b);
        }
        try self.w.writeAll("0, 0");
    }

    fn field_valid(self: *const Emitter, f: ir.Field) bool {
        const tb = self.prog.total_bits;
        assert(tb < gpu_ir.kind_bits(self.prog.word_kind));
        assert(self.lanes >= 1);
        return f.width <= 64 and f.offset <= tb and f.width <= tb - f.offset;
    }

    /// `write_mask` requires the field mask to lie inside the program state mask.
    fn field_in_state(self: *const Emitter, f: ir.Field) bool {
        const kind = self.prog.word_kind;
        assert(self.field_valid(f));
        assert(f.width <= 64);
        const full = ir.mask64(f.width);
        const m = gpu_ir.word_set_field(kind, gpu_ir.word_zero, f.offset, f.width, full);
        return gpu_ir.word_eql(kind, gpu_ir.word_and(kind, m, self.prog.state_mask), m);
    }

    fn mask_in_state(self: *const Emitter, m: WordVal) bool {
        const kind = self.prog.word_kind;
        assert(self.lanes >= 1);
        assert(self.prog.total_bits < gpu_ir.kind_bits(kind));
        return gpu_ir.word_eql(kind, gpu_ir.word_and(kind, m, self.prog.state_mask), m);
    }

    fn values_slice(self: *const Emitter, r: ir.Range) ?[]const u64 {
        const pool = self.prog.values;
        assert(pool.len <= std.math.maxInt(u32));
        if (r.start > pool.len or r.len > pool.len - r.start) return null;
        const out = pool[r.start..][0..r.len];
        assert(out.len == r.len);
        return out;
    }

    /// File-scope `static const` table (read-only data, no relocations) and its name id.
    fn emit_lut(self: *Emitter, vals: []const u64) Error!u32 {
        assert(vals.len <= std.math.maxInt(u32));
        const id = self.lut_id;
        self.lut_id += 1;
        assert(self.lut_id > id);
        if (vals.len == 0) {
            try self.w.print("static const u64 LUT{d}[1] = {{0}};\n", .{id});
            return id;
        }
        try self.w.print("static const u64 LUT{d}[{d}] = {{", .{ id, vals.len });
        for (vals, 0..) |v, i| {
            if (i % 6 == 0) try self.w.writeAll("\n  ");
            try self.w.print("0x{x}ull, ", .{v});
        }
        try self.w.writeAll("\n};\n");
        return id;
    }

    // ------------------------------------------------------------------ fast predicates

    fn emit_fast_preds(self: *Emitter) Error!void {
        const prog = self.prog;
        assert(prog.rule_updates.len <= std.math.maxInt(u32));
        assert(prog.rule_guards.len <= std.math.maxInt(u32));
        for (prog.rule_guards, 0..) |fp, i| {
            try self.emit_fast_fn("fpg", @intCast(i), fp);
        }
        for (prog.rule_updates, 0..) |u, i| switch (u) {
            .field => |fu| if (fu.condition) |c| try self.emit_fast_fn("fpu", @intCast(i), c),
            .conditional => |cw| try self.emit_fast_fn("fpu", @intCast(i), cw.condition),
            .sequence => {},
        };
        for (prog.invariants, 0..) |inv, i| {
            if (inv.fast) |fp| try self.emit_fast_fn("fpi", @intCast(i), fp);
        }
        if (prog.constraints_fast) |fp| try self.emit_fast_fn("fpc", 0, fp);
    }

    fn emit_fast_fn(
        self: *Emitter,
        prefix: []const u8,
        id: u32,
        fp: gpu_ir.GpuFastPred,
    ) Error!void {
        assert(prefix.len > 0);
        assert(self.lanes >= 1);
        var lut: u32 = 0;
        if (fp == .reject_table) {
            const tbl = fp.reject_table;
            const words = self.slice_of(u64, self.prog.reject_bits, tbl.rejects) orelse
                return self.unsupported("reject table range out of bounds");
            lut = try self.emit_lut(words);
        }
        try self.w.print("static int {s}{d}(const u64 *s, u32 *res) {{\n" ++
            "  u32 t_ = 0; (void)t_;\n", .{
            prefix, id,
        });
        switch (fp) {
            .constant => |c| try self.w.print(
                "  *res = {d}u; (void)s; return 0;\n",
                .{@intFromBool(c)},
            ),
            .test_ => |t| {
                try self.emit_pred_test(t);
                try self.w.writeAll("  *res = t_; return 0;\n");
            },
            .program => |r| try self.emit_pred_program(r),
            .reject_patterns => |r| try self.emit_reject_patterns(r),
            .reject_table => |tbl| try self.w.print(
                "  u64 raw_ = gf(s, {d}u, {d}u); u64 wi_ = raw_ >> 6;\n" ++
                    "  if (wi_ >= {d}ull) return 1;\n" ++
                    "  *res = (LUT{d}[wi_] & (1ull << (raw_ & 63u))) == 0; return 0;\n",
                .{ tbl.offset, tbl.width, tbl.rejects.len, lut },
            ),
        }
        try self.w.writeAll("}\n");
    }

    fn slice_of(self: *const Emitter, comptime T: type, pool: []const T, r: ir.Range) ?[]const T {
        assert(pool.len <= std.math.maxInt(u32));
        assert(self.lanes >= 1);
        if (r.start > pool.len or r.len > pool.len - r.start) return null;
        return pool[r.start..][0..r.len];
    }

    fn emit_pred_program(self: *Emitter, r: ir.Range) Error!void {
        const ops = self.slice_of(gpu_ir.GpuPredOp, self.prog.pred_ops, r) orelse
            return self.unsupported("predicate program range out of bounds");
        assert(ops.len == r.len);
        try self.w.writeAll("  u64 st_ = 0;\n");
        for (ops) |op| switch (op) {
            .test_ => |t| {
                try self.emit_pred_test(t);
                try self.w.writeAll("  st_ = (st_ << 1) | (u64)t_;\n");
            },
            .constant => |c| try self.w.print("  st_ = (st_ << 1) | {d}ull;\n", .{@intFromBool(c)}),
            .not => try self.w.writeAll("  st_ ^= 1ull;\n"),
            .and_ => try self.w.writeAll("  st_ = (st_ >> 1) & (st_ | ~1ull);\n"),
            .or_ => try self.w.writeAll("  st_ = (st_ >> 1) | (st_ & 1ull);\n"),
            .implies => try self.w.writeAll("  st_ = ((st_ >> 1) ^ 1ull) | (st_ & 1ull);\n"),
        };
        try self.w.writeAll("  *res = st_ != 0; return 0;\n");
        assert(self.lanes >= 1);
    }

    fn emit_reject_patterns(self: *Emitter, r: ir.Range) Error!void {
        const masks = self.slice_of(WordVal, self.prog.pattern_masks, r) orelse
            return self.unsupported("reject pattern range out of bounds");
        const vals = self.slice_of(WordVal, self.prog.pattern_values, r) orelse
            return self.unsupported("reject pattern range out of bounds");
        assert(masks.len == vals.len);
        for (masks, vals) |m, v| {
            try self.w.writeAll("  if (mtest(s, ");
            try self.word_lit(m);
            try self.w.writeAll(", ");
            try self.word_lit(v);
            try self.w.writeAll(")) { *res = 0; return 0; }\n");
        }
        try self.w.writeAll("  *res = 1; return 0;\n");
        assert(self.lanes >= 1);
    }

    /// Sets C local `t_` to the test outcome (or returns 1 from the enclosing function).
    fn emit_pred_test(self: *Emitter, t: gpu_ir.GpuPredTest) Error!void {
        assert(self.lanes >= 1);
        assert(self.prog.total_bits > 0 or self.prog.vars.len > 0);
        switch (t) {
            .mask => |m| {
                try self.w.writeAll("  t_ = (mtest(s, ");
                try self.word_lit(m.mask);
                try self.w.writeAll(", ");
                try self.word_lit(m.value);
                try self.w.print(") != {d});\n", .{@intFromBool(m.negate)});
            },
            .limit => |lim| try self.w.print("  t_ = ((gf(s, {d}u, {d}u) < 0x{x}ull) == {d});\n", .{
                lim.field.offset, lim.field.width, lim.cutoff, @intFromBool(lim.lower),
            }),
            .relation => |rel| try self.emit_relation(rel),
            .membership => |mem| try self.w.print(
                "  {{ u64 r_ = gf(s, {d}u, {d}u); if (r_ >= 64u) return 1;\n" ++
                    "    t_ = ((((0x{x}ull >> r_) & 1ull) != 0) != {d}); }}\n",
                .{ mem.field.offset, mem.field.width, mem.codes, @intFromBool(mem.negate) },
            ),
        }
    }

    fn emit_relation(self: *Emitter, rel: ir.FieldRelation) Error!void {
        assert(rel.lhs.width <= 64 and rel.rhs.width <= 64);
        assert(self.lanes >= 1);
        const op = cmp_text(rel.cmp);
        if (rel.lhs.int_base) |ba| {
            const bb = rel.rhs.int_base orelse
                return self.unsupported("relation with mixed integer encodings");
            try self.w.print("  {{ i64 a_ = (i64)gf(s, {d}u, {d}u) + (i64)", .{
                rel.lhs.offset, rel.lhs.width,
            });
            try self.print_i32(ba);
            try self.w.print("; i64 b_ = (i64)gf(s, {d}u, {d}u) + (i64)", .{
                rel.rhs.offset, rel.rhs.width,
            });
            try self.print_i32(bb);
            try self.w.print("; t_ = (a_ {s} b_); }}\n", .{op});
            return;
        }
        try self.w.print("  t_ = (gf(s, {d}u, {d}u) {s} gf(s, {d}u, {d}u));\n", .{
            rel.lhs.offset, rel.lhs.width, op, rel.rhs.offset, rel.rhs.width,
        });
    }

    fn compact_expr(self: *Emitter, start: u32, len: u16) Error!void {
        const all = self.prog.compact_guards;
        assert(all.len <= std.math.maxInt(u32));
        if (@as(usize, start) + len > all.len) return self.unsupported("compact guard range");
        try self.w.writeAll("1");
        for (all[start..][0..len]) |cg| {
            assert(cg.width_a > 0 and cg.width_a <= 64);
            const a_off = cg.off_a;
            const a_w = cg.width_a;
            switch (cg.kind) {
                .membership => try self.w.print(
                    " && (gf(cur, {d}u, {d}u) < 64u && ((0x{x}ull >> gf(cur, {d}u, {d}u)) & 1ull))",
                    .{ a_off, a_w, cg.imm, a_off, a_w },
                ),
                .limit_lt => try self.w.print(" && (gf(cur, {d}u, {d}u) < 0x{x}ull)", .{
                    a_off, a_w, cg.imm,
                }),
                .limit_ge => try self.w.print(" && (gf(cur, {d}u, {d}u) >= 0x{x}ull)", .{
                    a_off, a_w, cg.imm,
                }),
                .rel_eq, .rel_ne, .rel_lt, .rel_le => try self.w.print(
                    " && (gf(cur, {d}u, {d}u) {s} gf(cur, {d}u, {d}u))",
                    .{ a_off, a_w, guard_rel_text(cg.kind), cg.off_b, cg.width_b },
                ),
            }
        }
    }

    // ------------------------------------------------------------------ predicate tapes

    fn emit_pred_tapes(self: *Emitter) Error!void {
        const prog = self.prog;
        assert(prog.implied_actions.len <= 64 * 1024);
        assert(prog.except_invs.len <= 64 * 1024);
        for (prog.invariants, 0..) |inv, i| {
            if (inv.fast == null) try self.emit_pred_fn("pinv", @intCast(i), inv.ops, .predicate);
        }
        if (prog.constraints_fast == null) {
            if (prog.constraints) |r| try self.emit_pred_fn("pcons", 0, r, .predicate);
        }
        if (prog.state_domain) |r| try self.emit_pred_fn("pdom", 0, r, .predicate);
        for (prog.implied_inits, 0..) |r, i| {
            try self.emit_pred_fn("pii", @intCast(i), r, .predicate);
        }
        for (prog.implied_actions, 0..) |r, i| {
            try self.emit_pred_fn("pia", @intCast(i), r, .implied);
        }
        for (prog.except_invs, 0..) |ei, i| {
            try self.emit_pred_fn("pex", @intCast(i), ei.body_ops, .except_body);
        }
    }

    fn emit_pred_fn(
        self: *Emitter,
        prefix: []const u8,
        id: u32,
        range: ir.Range,
        mode: TapeMode,
    ) Error!void {
        assert(mode != .action);
        assert(prefix.len > 0);
        var name_buf: [32]u8 = undefined;
        const name = std.fmt.bufPrint(&name_buf, "{s}{d}", .{ prefix, id }) catch unreachable;
        const tape = self.slice_of(GpuOp, self.prog.ops, range) orelse {
            try self.w.print(
                "static int {s}(AotShared *sh, u32 wid, const u64 *cur, const u64 *nx, " ++
                    "u64 k0, u64 *res) {{ (void)sh; (void)wid; (void)cur; (void)nx; " ++
                    "(void)k0; (void)res; return 1; }}\n",
                .{name},
            );
            return;
        };
        try compile_tape(self, name, tape, .{ .mode = mode });
    }

    // ------------------------------------------------------------------ checks

    fn emit_checks(self: *Emitter) Error!void {
        assert(self.prog.invariants.len <= std.math.maxInt(u32));
        assert(self.lanes >= 1);
        try self.emit_inv_fns();
        try self.emit_chk_invs();
        try self.emit_chk_simple();
        try self.emit_chk_implied();
        try self.emit_except_check();
    }

    fn emit_inv_fns(self: *Emitter) Error!void {
        const prog = self.prog;
        assert(prog.invariants.len <= std.math.maxInt(u32));
        for (prog.invariants, 0..) |inv, i| {
            try self.w.print(
                "static int inv{d}(AotShared *sh, u32 wid, const u64 *s, u32 *ok) {{\n",
                .{i},
            );
            if (inv.fast != null) {
                try self.w.print("  (void)sh; (void)wid; return fpi{d}(s, ok);\n}}\n", .{i});
            } else {
                try self.w.print(
                    "  u64 v_; if (pinv{d}(sh, wid, s, 0, 0, &v_)) return 1;\n" ++
                        "  if (v_ > 1u) return 1; *ok = (u32)v_; return 0;\n}}\n",
                    .{i},
                );
            }
        }
        try self.w.writeAll(
            "static int inv_at(AotShared *sh, u32 wid, u32 ix, const u64 *s, u32 *ok) {\n" ++
                "  switch (ix) {\n",
        );
        for (0..prog.invariants.len) |i| {
            try self.w.print("  case {d}u: return inv{d}(sh, wid, s, ok);\n", .{ i, i });
        }
        try self.w.writeAll(
            "  default: (void)sh; (void)wid; (void)s; (void)ok; return 1;\n  }\n}\n",
        );
        assert(self.lanes >= 1);
    }

    /// `gpu_sim.check_invariants`: except verdict, init scan, trusted mask, per-action index
    /// lists, then the full scan.
    fn emit_chk_invs(self: *Emitter) Error!void {
        assert(self.lanes >= 1);
        const prog = self.prog;
        const n = prog.invariants.len;
        assert(n <= std.math.maxInt(u32));
        try self.w.writeAll(
            "static int inv_scan(AotShared *sh, u32 wid, const u64 *s, i32 *vi) {\n" ++
                "  u32 ok = 1; (void)ok; (void)sh; (void)wid; (void)s;\n",
        );
        for (0..n) |i| {
            try self.w.print(
                "  if (inv{d}(sh, wid, s, &ok)) return 1; if (!ok) {{ *vi = {d}; return 0; }}\n",
                .{ i, i },
            );
        }
        try self.w.writeAll("  return 0;\n}\n");
        try self.w.writeAll(
            \\static int chk_invs(AotShared *sh, u32 wid, const u64 *s, u32 aid, u64 im,
            \\    i32 ev, int is_init, i32 *vi) {
            \\  u32 ok = 1; (void)aid; (void)ok; (void)sh; (void)wid;
            \\  *vi = -1;
            \\  if (ev >= 0) { *vi = ev; return 0; }
            \\  if (is_init) return inv_scan(sh, wid, s, vi);
            \\  if (im == 0) return 0;
            \\
        );
        if (prog.trusted_domains) {
            try self.w.print(
                "  if (im != ALL_INV) {{ u64 m_ = im;\n" ++
                    "    while (m_) {{ u32 ix = (u32)__builtin_ctzll(m_);\n" ++
                    "    if (ix >= {d}u) return 1; if (inv_at(sh, wid, ix, s, &ok)) return 1;\n" ++
                    "    if (!ok) {{ *vi = (i32)ix; return 0; }} m_ &= m_ - 1u; }}\n",
                .{n},
            );
            if (n > 64) {
                try self.w.print(
                    "    for (u32 ix = 64u; ix < {d}u; ix++) {{\n" ++
                        "      if (inv_at(sh, wid, ix, s, &ok)) return 1;\n" ++
                        "      if (!ok) {{ *vi = (i32)ix; return 0; }} }}\n",
                    .{n},
                );
            }
            try self.w.writeAll("    return 0; }\n");
        }
        try self.emit_action_inv_indices();
        try self.w.writeAll("  return inv_scan(sh, wid, s, vi);\n}\n");
    }

    fn emit_action_inv_indices(self: *Emitter) Error!void {
        assert(self.prog.action_inv_indices.len <= std.math.maxInt(u32));
        const prog = self.prog;
        assert(prog.inv_indices.len <= std.math.maxInt(u32));
        if (prog.action_inv_indices.len == 0) return;
        var starts: std.ArrayList(u64) = .empty;
        defer starts.deinit(self.gpa);
        var idx: std.ArrayList(u64) = .empty;
        defer idx.deinit(self.gpa);
        for (prog.action_inv_indices) |r| {
            const slice = self.slice_of(u32, prog.inv_indices, r) orelse
                return self.unsupported("action invariant index range out of bounds");
            try starts.append(self.gpa, (@as(u64, @intCast(idx.items.len)) << 32) | r.len);
            for (slice) |v| try idx.append(self.gpa, v);
        }
        const sl = try self.emit_lut(starts.items);
        const il = try self.emit_lut(idx.items);
        try self.w.print(
            "  if (aid < {d}u) {{ u64 se_ = LUT{d}[aid]; u32 b_ = (u32)(se_ >> 32);\n" ++
                "    u32 n_ = (u32)se_;\n" ++
                "    for (u32 j_ = 0; j_ < n_; j_++) {{ u32 ix = (u32)LUT{d}[b_ + j_];\n" ++
                "      if (im != ALL_INV && ix < 64u && !((im >> ix) & 1ull)) continue;\n" ++
                "      if (inv_at(sh, wid, ix, s, &ok)) return 1;\n" ++
                "      if (!ok) {{ *vi = (i32)ix; return 0; }} }}\n" ++
                "    return 0; }}\n",
            .{ prog.action_inv_indices.len, sl, il },
        );
    }

    fn emit_chk_simple(self: *Emitter) Error!void {
        const prog = self.prog;
        assert(self.lanes >= 1);
        try self.w.writeAll(
            "static int chk_domain(AotShared *sh, u32 wid, const u64 *s, u32 *ok) {\n",
        );
        if (prog.state_domain != null) {
            try self.w.writeAll("  u64 v_; if (pdom0(sh, wid, s, 0, 0, &v_)) return 1;\n" ++
                "  if (v_ > 1u) return 1;\n" ++
                "  *ok = (u32)v_; return 0;\n}\n");
        } else {
            try self.w.writeAll("  (void)sh; (void)wid; (void)s; *ok = 1; return 0;\n}\n");
        }
        try self.w.writeAll(
            "static int chk_cons(AotShared *sh, u32 wid, const u64 *s, u32 *ok) {\n",
        );
        if (prog.constraints_fast != null) {
            try self.w.writeAll("  (void)sh; (void)wid; return fpc0(s, ok);\n}\n");
        } else if (prog.constraints != null) {
            try self.w.writeAll("  u64 v_; if (pcons0(sh, wid, s, 0, 0, &v_)) return 1;\n" ++
                "  if (v_ > 1u) return 1;\n" ++
                "  *ok = (u32)v_; return 0;\n}\n");
        } else {
            try self.w.writeAll("  (void)sh; (void)wid; (void)s; *ok = 1; return 0;\n}\n");
        }
        assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    }

    fn emit_chk_implied(self: *Emitter) Error!void {
        const prog = self.prog;
        assert(prog.implied_actions.len <= std.math.maxInt(u32));
        try self.w.writeAll(
            "static int chk_impl(AotShared *sh, u32 wid, const u64 *cur, const u64 *nx, " ++
                "u32 *ok) {\n" ++
                "  u64 v_; (void)v_; (void)sh; (void)wid; (void)cur; (void)nx;\n",
        );
        for (0..prog.implied_actions.len) |i| {
            try self.w.print(
                "  if (pia{d}(sh, wid, cur, nx, 0, &v_)) return 1; if (v_ > 1u) return 1;\n" ++
                    "  if (!v_) {{ *ok = 0; return 0; }}\n",
                .{i},
            );
        }
        try self.w.writeAll("  *ok = 1; return 0;\n}\n");
        try self.w.writeAll(
            "static int chk_impl_init(AotShared *sh, u32 wid, const u64 *s, u32 *ok) {\n" ++
                "  u64 v_; (void)v_; (void)sh; (void)wid; (void)s;\n",
        );
        for (0..prog.implied_inits.len) |i| {
            try self.w.print(
                "  if (pii{d}(sh, wid, s, 0, 0, &v_)) return 1; if (v_ > 1u) return 1;\n" ++
                    "  if (!v_) {{ *ok = 0; return 0; }}\n",
                .{i},
            );
        }
        try self.w.writeAll("  *ok = 1; return 0;\n}\n");
        assert(self.lanes >= 1);
    }

    fn emit_except_check(self: *Emitter) Error!void {
        assert(self.lanes >= 1);
        const prog = self.prog;
        assert(prog.except_invs.len <= std.math.maxInt(u32));
        try self.w.writeAll(
            "HID int exc_chk(AotShared *sh, u32 wid, const u64 *st, u32 layout, u64 key, " ++
                "u64 mask, i32 *vi) {\n  u64 v_; u32 in_; (void)v_; (void)in_; (void)sh; " ++
                "(void)wid; (void)st; (void)layout;\n  (void)key; (void)mask;\n  *vi = -1;\n",
        );
        for (prog.except_invs, 0..) |ei, j| {
            try self.w.print("  if (layout == {d}u && (0x{x}ull & mask)) {{\n    in_ = 0;\n", .{
                ei.fcn_layout, ei.inv_mask,
            });
            if (ei.key_range) |kr| {
                try self.w.writeAll("    { i64 kk_ = (i64)key; if (kk_ < -2147483647LL - 1 || " ++
                    "kk_ > 2147483647LL) return 1;\n      in_ = (kk_ >= ");
                try self.print_i32(kr.lo);
                try self.w.writeAll(" && kk_ <= ");
                try self.print_i32(kr.hi);
                try self.w.writeAll("); }\n");
            } else {
                try self.emit_key_membership(ei.domain_keys);
            }
            try self.w.print(
                "    if (in_) {{ if (pex{d}(sh, wid, st, 0, key, &v_)) return 1;\n" ++
                    "      if (v_ > 1u) return 1;\n" ++
                    "      if (!v_) {{ *vi = (i32)__builtin_ctzll(0x{x}ull & mask);\n" ++
                    "        return 0; }} }}\n" ++
                    "  }}\n",
                .{ j, ei.inv_mask },
            );
        }
        try self.w.writeAll("  return 0;\n}\n");
    }

    fn emit_key_membership(self: *Emitter, r: ir.Range) Error!void {
        assert(self.lanes >= 1);
        const keys = self.values_slice(r) orelse {
            try self.w.writeAll("    return 1;\n");
            return;
        };
        assert(keys.len == r.len);
        try self.w.writeAll("    switch (key) {\n");
        for (keys, 0..) |k, i| {
            if (std.mem.indexOfScalar(u64, keys[0..i], k) != null) continue;
            try self.w.print("    case 0x{x}ull:\n", .{k});
        }
        if (keys.len > 0) try self.w.writeAll("      in_ = 1; break;\n");
        try self.w.writeAll("    default: break;\n    }\n");
    }

    // ------------------------------------------------------------------ rules

    fn emit_rules(self: *Emitter) Error!void {
        assert(self.prog.delta_rules.len <= std.math.maxInt(u32));
        const prog = self.prog;
        assert(prog.bit_rules.len <= std.math.maxInt(u32));
        try self.w.writeAll("static int rules_bit(Ctx *c) {\n  const u64 *cur = c->cur; " ++
            "int r_ = 0; (void)cur; (void)r_;\n");
        for (prog.bit_rules) |br| {
            try self.w.writeAll("  if (mtest(cur, ");
            try self.word_lit(br.guard_mask);
            try self.w.writeAll(", ");
            try self.word_lit(br.guard_val);
            try self.w.writeAll(")) { u64 nx[L];\n" ++
                "    for (u32 i = 0; i < L; i++) nx[i] = (cur[i] & ");
            try self.word_lit(br.write_keep);
            try self.w.writeAll("[i]) | ");
            try self.word_lit(br.write_set);
            try self.w.print("[i];\n" ++
                "    r_ = cand(c, nx, {d}u, 0x{x}ull, -1, 1ull); if (r_) return r_; }}\n", .{
                br.action_id, br.check_inv_mask,
            });
        }
        try self.w.writeAll("  return 0;\n}\n");
        for (prog.delta_rules, 0..) |dr, i| try self.emit_delta_rule(@intCast(i), dr);
    }

    fn emit_delta_rule(self: *Emitter, id: u32, dr: gpu_ir.GpuDeltaRule) Error!void {
        const prog = self.prog;
        assert(id < prog.delta_rules.len);
        assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
        try self.w.print("static int dr{d}(Ctx *c) {{\n  const u64 *cur = c->cur;\n" ++
            "  if (!mtest(cur, ", .{id});
        try self.word_lit(dr.rule.guard_mask);
        try self.w.writeAll(", ");
        try self.word_lit(dr.rule.guard_val);
        try self.w.writeAll(")) return 0;\n  if (!(");
        try self.compact_expr(dr.compact_start, dr.compact_len);
        try self.w.writeAll(")) return 0;\n");
        const guards = self.slice_of(gpu_ir.GpuFastPred, prog.rule_guards, .{
            .start = dr.slow_start,
            .len = dr.slow_len,
        }) orelse return self.unsupported("delta rule guard range out of bounds");
        for (0..guards.len) |g| {
            try self.w.print("  {{ u32 v_; if (fpg{d}(cur, &v_)) return ST_BAIL;\n" ++
                "    if (!v_) return 0; }}\n", .{
                dr.slow_start + g,
            });
        }
        try self.w.writeAll("  u64 nx[L];\n  for (u32 i = 0; i < L; i++) nx[i] = (cur[i] & ");
        try self.word_lit(dr.rule.write_keep);
        try self.w.writeAll("[i]) | ");
        try self.word_lit(dr.rule.write_set);
        try self.w.writeAll("[i];\n");
        const ups = self.slice_of(gpu_ir.GpuRuleUpdate, prog.rule_updates, .{
            .start = dr.update_start,
            .len = dr.update_len,
        }) orelse return self.unsupported("delta rule update range out of bounds");
        for (ups, 0..) |u, k| try self.emit_rule_update(dr.update_start + @as(u32, @intCast(k)), u);
        try self.w.print("  return cand(c, nx, {d}u, 0x{x}ull, -1, 1ull);\n}}\n", .{
            dr.rule.action_id, dr.rule.check_inv_mask,
        });
    }

    fn emit_rule_update(self: *Emitter, uid: u32, u: gpu_ir.GpuRuleUpdate) Error!void {
        assert(self.lanes >= 1);
        assert(uid < self.prog.rule_updates.len);
        switch (u) {
            .field => |fu| {
                if (fu.condition != null) {
                    try self.w.print("  {{ u32 cy_; if (fpu{d}(cur, &cy_)) return ST_BAIL;\n" ++
                        "    if (cy_) {{\n", .{uid});
                    try self.emit_update_value(fu.field, fu.yes);
                    try self.w.writeAll("    } else {\n");
                    try self.emit_update_value(fu.field, fu.no);
                    try self.w.writeAll("    } }\n");
                } else {
                    try self.emit_update_value(fu.field, fu.yes);
                }
            },
            .sequence => |su| try self.emit_seq_update(su),
            .conditional => |cw| {
                try self.w.print("  {{ u32 cy_; if (fpu{d}(cur, &cy_)) return ST_BAIL;\n" ++
                    "    for (u32 i = 0; i < L; i++) {{ u64 kp_ = cy_ ? ", .{uid});
                try self.word_lit(cw.yes_keep);
                try self.w.writeAll("[i] : ");
                try self.word_lit(cw.no_keep);
                try self.w.writeAll("[i]; u64 st_ = cy_ ? ");
                try self.word_lit(cw.yes_set);
                try self.w.writeAll("[i] : ");
                try self.word_lit(cw.no_set);
                try self.w.writeAll("[i];\n      nx[i] = (nx[i] & ~");
                try self.word_lit(cw.mask);
                try self.w.writeAll("[i]) | ((cur[i] & kp_) | st_); } }\n");
            },
        }
    }

    /// `eval_update_value` + `word_set_field` (its width assert becomes a bail).
    fn emit_update_value(self: *Emitter, f: ir.Field, uv: ir.UpdateValue) Error!void {
        const kb = gpu_ir.kind_bits(self.prog.word_kind);
        assert(kb >= 32);
        if (uv != .keep and (f.width > 64 or f.offset > kb or f.width > kb - f.offset)) {
            return self.w.writeAll("    return ST_BAIL;\n");
        }
        switch (uv) {
            .keep => {},
            .constant => |cval| {
                if (cval > ir.mask64(f.width)) return self.w.writeAll("    return ST_BAIL;\n");
                try self.w.print("    setf(nx, {d}u, {d}u, 0x{x}ull);\n", .{
                    f.offset,
                    f.width,
                    cval,
                });
            },
            .copy => |src| try self.emit_update_copy(f, src),
            .delta => |d| try self.emit_update_delta(f, d.source, d.step),
        }
        assert(self.lanes >= 1);
    }

    fn emit_update_copy(self: *Emitter, f: ir.Field, src: ir.Field) Error!void {
        assert(f.width <= 64);
        assert(self.lanes >= 1);
        if (!self.field_valid(src)) return self.w.writeAll("    return ST_BAIL;\n");
        try self.w.print("    {{ u64 rw_ = gf(cur, {d}u, {d}u);\n", .{ src.offset, src.width });
        const same = if (src.int_base) |a|
            (if (f.int_base) |b| a == b else false)
        else
            f.int_base == null;
        if (same) {
            try self.w.print("      if (rw_ > 0x{x}ull) return ST_BAIL;\n", .{f.max_code});
        } else {
            try self.w.print("      u64 dv_; if (dec(rw_, 0x{x}ull, ", .{src.max_code});
            try self.base_args(src);
            try self.w.print(", &dv_)) return ST_BAIL;\n      if (enc(dv_, 0x{x}ull, {d}u, ", .{
                f.max_code, f.width,
            });
            try self.base_args(f);
            try self.w.writeAll(", &rw_)) return ST_BAIL;\n");
        }
        try self.w.print("      if (rw_ > mask64({d}u)) return ST_BAIL;\n" ++
            "      setf(nx, {d}u, {d}u, rw_); }}\n", .{
            f.width, f.offset, f.width,
        });
    }

    fn emit_update_delta(self: *Emitter, f: ir.Field, src: ir.Field, step: i8) Error!void {
        assert(f.width <= 64);
        assert(self.lanes >= 1);
        const sb = src.int_base orelse return self.w.writeAll("    return ST_BAIL;\n");
        const fb = f.int_base orelse return self.w.writeAll("    return ST_BAIL;\n");
        if (f.max_code > std.math.maxInt(i64) or !self.field_valid(src)) {
            return self.w.writeAll("    return ST_BAIL;\n");
        }
        try self.w.print("    {{ i64 v_ = (i64)gf(cur, {d}u, {d}u) + (i64)", .{
            src.offset,
            src.width,
        });
        try self.print_i32(sb);
        try self.w.print(" + ({d}); i64 d_ = v_ - (i64)", .{step});
        try self.print_i32(fb);
        try self.w.print(
            ";\n      if (d_ < 0 || d_ > {d}LL) return ST_BAIL;\n" ++
                "      if ((u64)d_ > mask64({d}u)) return ST_BAIL;\n" ++
                "      setf(nx, {d}u, {d}u, (u64)d_); }}\n",
            .{ f.max_code, f.width, f.offset, f.width },
        );
    }

    fn emit_seq_update(self: *Emitter, su: ir.SequenceUpdate) Error!void {
        const seqs = self.prog.sequences;
        assert(seqs.len <= std.math.maxInt(u32));
        if (su.write.from.layout >= seqs.len or su.write.to >= seqs.len) {
            return self.w.writeAll("  return ST_BAIL;\n");
        }
        const src = seqs[su.write.from.layout];
        const dst = seqs[su.write.to];
        try self.w.writeAll("  { u64 nin_[L]; for (u32 i = 0; i < L; i++) nin_[i] = nx[i];\n");
        try self.w.print("    const u64 *sw_ = {s}; u64 er_ = 0; (void)er_;\n", .{
            if (su.write.from.source == .next) "nin_" else "cur",
        });
        switch (su.operation) {
            .tail => try self.w.writeAll("    if (sq_tail(nx, sw_, "),
            .append_constant => |cval| {
                try self.w.print("    if (enc(0x{x}ull, 0x{x}ull, {d}u, ", .{
                    cval, dst.first.max_code, dst.first.width,
                });
                try self.base_args(dst.first);
                try self.w.writeAll(", &er_)) return ST_BAIL;\n    if (sq_app(nx, sw_, er_, ");
            },
            .append_head => |hl| try self.emit_append_head(hl, dst),
        }
        try self.seq_args(src);
        try self.w.writeAll(", ");
        try self.seq_args(dst);
        try self.w.writeAll(")) return ST_BAIL; }\n");
        assert(self.lanes >= 1);
    }

    fn emit_append_head(self: *Emitter, layout: u32, dst: ir.Sequence) Error!void {
        assert(self.lanes >= 1);
        const seqs = self.prog.sequences;
        assert(dst.first.width <= 64);
        const dead = "    return ST_BAIL;\n    if (sq_app(nx, sw_, 0, ";
        if (layout >= seqs.len) return self.w.writeAll(dead);
        const hs = seqs[layout];
        if (hs.capacity == 0) return self.w.writeAll(dead);
        try self.w.print("    if (gf(cur, {d}u, {d}u) == 0u) return ST_BAIL;\n", .{
            hs.len.offset, hs.len.width,
        });
        try self.w.print("    {{ u64 hv_; if (rdf(cur, {d}u, {d}u, 0x{x}ull, ", .{
            hs.first.offset, hs.first.width, hs.first.max_code,
        });
        try self.base_args(hs.first);
        try self.w.print(", &hv_)) return ST_BAIL;\n      if (enc(hv_, 0x{x}ull, {d}u, ", .{
            dst.first.max_code, dst.first.width,
        });
        try self.base_args(dst.first);
        try self.w.writeAll(", &er_)) return ST_BAIL; }\n    if (sq_app(nx, sw_, er_, ");
    }

    /// `len_off, len_w, first_off, first_w, stride, capacity` of a sequence layout.
    fn seq_args(self: *Emitter, s: ir.Sequence) Error!void {
        const stride: u32 = if (s.stride == 0) s.first.width else s.stride;
        assert(s.len.width <= 64 and s.first.width <= 64);
        assert(self.lanes >= 1);
        try self.w.print("{d}u, {d}u, {d}u, {d}u, {d}u, {d}u", .{
            s.len.offset, s.len.width, s.first.offset, s.first.width, stride, s.capacity,
        });
    }

    // ------------------------------------------------------------------ actions

    fn emit_actions(self: *Emitter) Error!void {
        const prog = self.prog;
        assert(prog.actions.len <= std.math.maxInt(u32));
        for (prog.actions, 0..) |act, i| {
            try self.emit_action(@intCast(i), act);
        }
        assert(self.lanes >= 1);
    }

    fn emit_action(self: *Emitter, id: u32, act: gpu_ir.GpuAction) Error!void {
        const prog = self.prog;
        assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
        assert(id < prog.actions.len);
        var name_buf: [32]u8 = undefined;
        const name = std.fmt.bufPrint(&name_buf, "act{d}", .{id}) catch unreachable;
        const tape = self.slice_of(GpuOp, prog.ops, act.ops);
        if (act.pop_grid == null and tape != null and act.entry <= tape.?.len) {
            return compile_tape(self, name, tape.?, .{
                .mode = .action,
                .action = act,
            });
        }
        try self.w.print("static int {s}(Ctx *c) {{\n  const u64 *cur = c->cur;\n", .{name});
        try self.emit_action_guards(act);
        if (act.pop_grid) |range| {
            try self.emit_pop_grid_action(range, act.action_id);
        } else {
            try self.w.writeAll("  return ST_BAIL;\n");
        }
        try self.w.writeAll("}\n");
    }

    /// The `run_gpu_action` pre-filters: guard mask, compact guards, and the slow guard.
    fn emit_action_guards(self: *Emitter, act: gpu_ir.GpuAction) Error!void {
        assert(self.lanes >= 1);
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        if (act.has_guard_mask) {
            try self.w.writeAll("  if (!mtest(cur, ");
            try self.word_lit(act.guard_mask);
            try self.w.writeAll(", ");
            try self.word_lit(act.guard_val);
            try self.w.writeAll(")) return 0;\n");
        }
        try self.w.writeAll("  if (!(");
        try self.compact_expr(act.compact_start, act.compact_len);
        try self.w.writeAll(")) return 0;\n");
        if (act.slow_guard) |sg| {
            if (sg >= self.prog.rule_guards.len) return self.unsupported("slow guard index");
            try self.w.print("  {{ u32 v_; if (fpg{d}(cur, &v_)) return ST_BAIL;\n" ++
                "    if (!v_) return 0; }}\n", .{
                sg,
            });
        }
    }

    fn emit_pop_grid_action(self: *Emitter, range: ir.Range, action_id: u32) Error!void {
        assert(self.lanes >= 1);
        const prog = self.prog;
        const kb = gpu_ir.kind_bits(prog.word_kind);
        assert(kb >= 32);
        const cells = self.slice_of(gpu_ir.GpuPopGridCell, prog.pop_grid_cells, range) orelse
            return self.w.writeAll("  return ST_BAIL;\n");
        try self.w.writeAll("  u64 nx[L] = {0}; u32 a_;\n");
        for (cells) |cell| {
            if (cell.output_bit >= kb) return self.w.writeAll("  return ST_BAIL;\n");
            try self.emit_pop_rule(cell.rule, "a_", "return ST_BAIL");
            try self.w.print("  if (a_) nx[{d}u] |= 1ull << {d}u;\n", .{
                cell.output_bit / 64, cell.output_bit % 64,
            });
        }
        try self.w.print("  return cand(c, nx, {d}u, ALL_INV, -1, 1ull);\n", .{action_id});
    }

    /// `eval_pop_rule` on `cur` into C local `dst` (`fail` aborts on a bail).
    fn emit_pop_rule(
        self: *Emitter,
        rule: gpu_ir.GpuPopRule,
        dst: []const u8,
        fail: []const u8,
    ) Error!void {
        assert(dst.len > 0);
        assert(fail.len > 0);
        if (rule.self_bit >= self.prog.total_bits) return self.w.print("  {s};\n", .{fail});
        try self.w.writeAll("  { u32 n_ = popc_and(cur, ");
        try self.word_lit(rule.nbr_mask);
        try self.w.print(
            "); if (n_ >= 64u) {s};\n    u64 lut_ = gf(cur, {d}u, 1u) ? 0x{x}ull : 0x{x}ull;\n" ++
                "    {s} = (u32)((lut_ >> n_) & 1ull); }}\n",
            .{ fail, rule.self_bit, rule.alive_lut, rule.dead_lut, dst },
        );
    }

    fn emit_expand(self: *Emitter) Error!void {
        const prog = self.prog;
        assert(prog.delta_rules.len <= std.math.maxInt(u32));
        assert(prog.actions.len <= std.math.maxInt(u32));
        try self.w.writeAll("static int expand_one(Ctx *c) {\n" ++
            "  int r_ = rules_bit(c); if (r_) return r_;\n");
        for (0..prog.delta_rules.len) |i| {
            try self.w.print("  r_ = dr{d}(c); if (r_) return r_;\n", .{i});
        }
        for (0..prog.actions.len) |i| {
            try self.w.print("  r_ = act{d}(c); if (r_) return r_;\n", .{i});
        }
        try self.w.writeAll(
            \\  r_ = flush(c); if (r_) return r_;
            \\  AotWorker *w = c->w;
            \\  if (w->check_deadlock && c->emitted == 0u) return viol(c, VK_DEADLOCK, -1, c->cur);
            \\  w->expanded++; w->deg_sum += c->fresh;
            \\  if (c->fresh > w->deg_max) w->deg_max = c->fresh;
            \\  w->deg_hist[c->fresh]++;
            \\  return 0;
            \\}
            \\
        );
    }
};

fn cmp_text(c: ir.IntCmp) []const u8 {
    assert(@intFromEnum(c) <= @intFromEnum(ir.IntCmp.ge));
    const s: []const u8 = switch (c) {
        .eq => "==",
        .ne => "!=",
        .lt => "<",
        .le => "<=",
        .gt => ">",
        .ge => ">=",
    };
    assert(s.len > 0);
    return s;
}

fn guard_rel_text(k: ir.GuardKind) []const u8 {
    assert(@intFromEnum(k) >= @intFromEnum(ir.GuardKind.rel_eq));
    const s: []const u8 = switch (k) {
        .rel_eq => "==",
        .rel_ne => "!=",
        .rel_lt => "<",
        .rel_le => "<=",
        else => unreachable,
    };
    assert(s.len > 0);
    return s;
}

// ====================================================================== tape compiler

const TapeMode = enum { action, predicate, implied, except_body };

const TapeSpec = struct {
    mode: TapeMode,
    action: ?gpu_ir.GpuAction = null,
};

const LoopKind = enum { ints, idx, set };

const LoopInfo = struct {
    pc: u32,
    end: u32,
    mode: ir.LoopMode,
    slot: u4,
    kind: LoopKind,
    base: i32 = 0,
    values: ir.Range = .{},
    h0: i32 = -1,
    stored: u16 = 0,
};

const max_stack: i32 = 64;
const max_loops: usize = 16;

const Tape = struct {
    em: *Emitter,
    ops: []const GpuOp,
    spec: TapeSpec,
    /// Stack height on entry to each pc (`-1`: unreachable); index `ops.len` is the tape end.
    in_h: []i32,
    /// Innermost static loop at each pc (`-1`: top level).
    ctx: []i32,
    /// Ops that bail unconditionally when reached (decided statically).
    bail_at: []bool,
    /// `LUT<id>` of each reachable `lut_lookup` op (`maxInt`: none).
    lut_of: []u32,
    loops: std.ArrayList(LoopInfo) = .empty,
    max_h: i32 = 0,

    fn deinit(self: *Tape) void {
        const gpa = self.em.gpa;
        assert(self.in_h.len == self.ops.len + 1);
        assert(self.ctx.len == self.ops.len + 1);
        gpa.free(self.in_h);
        gpa.free(self.ctx);
        gpa.free(self.bail_at);
        gpa.free(self.lut_of);
        self.loops.deinit(gpa);
    }

    fn is_action(self: *const Tape) bool {
        assert(self.ops.len <= std.math.maxInt(u32));
        assert(self.in_h.len == self.ops.len + 1);
        return self.spec.mode == .action;
    }

    fn can_emit(self: *const Tape, pc: u32) bool {
        assert(pc <= self.ops.len);
        assert(self.ctx.len == self.ops.len + 1);
        if (!self.is_action()) return false;
        const k = self.ctx[pc];
        return k < 0 or self.loops.items[@intCast(k)].mode == .emit;
    }

    /// `read_word(.current)` bails when the action id is the `no_action` sentinel.
    fn current_ok(self: *const Tape) bool {
        assert(self.ops.len <= std.math.maxInt(u32));
        assert(self.in_h.len > 0);
        const act = self.spec.action orelse return true;
        return act.action_id != gpu_ir.no_action;
    }

    fn floor_at(self: *const Tape, pc: u32) i32 {
        assert(pc <= self.ops.len);
        const k = self.ctx[pc];
        if (k < 0) return 0;
        const h0 = self.loops.items[@intCast(k)].h0;
        assert(h0 >= 0);
        return h0;
    }
};

fn compile_tape(em: *Emitter, name: []const u8, ops: []const GpuOp, spec: TapeSpec) Error!void {
    assert(name.len > 0);
    assert(ops.len <= std.math.maxInt(u32) - 1);
    const gpa = em.gpa;
    var t: Tape = .{
        .em = em,
        .ops = ops,
        .spec = spec,
        .in_h = try gpa.alloc(i32, ops.len + 1),
        .ctx = try gpa.alloc(i32, ops.len + 1),
        .bail_at = try gpa.alloc(bool, ops.len + 1),
        .lut_of = try gpa.alloc(u32, ops.len + 1),
    };
    defer t.deinit();
    @memset(t.lut_of, std.math.maxInt(u32));
    @memset(t.in_h, -1);
    @memset(t.ctx, -1);
    @memset(t.bail_at, false);
    try scan_loops(&t);
    const entry: u32 = if (spec.action) |a| a.entry else 0;
    assert(entry <= ops.len);
    t.in_h[entry] = 0;
    var pc: u32 = entry;
    while (pc < ops.len) : (pc += 1) {
        if (t.in_h[pc] < 0) continue;
        try analyze_op(&t, pc);
    }
    try emit_tape_fn(&t, name, entry);
}

/// Static loop nesting. Invalid loop ops (the simulator bails on them) become bail ops.
fn scan_loops(t: *Tape) Error!void {
    const gpa = t.em.gpa;
    assert(t.ops.len < std.math.maxInt(u32));
    var stack: [max_loops]u32 = undefined;
    var depth: usize = 0;
    for (t.ops, 0..) |op, i| {
        const pc: u32 = @intCast(i);
        while (depth > 0 and pc >= t.loops.items[stack[depth - 1]].end) depth -= 1;
        t.ctx[pc] = if (depth > 0) @intCast(stack[depth - 1]) else -1;
        if (op == .store_local and depth > 0) {
            const li = &t.loops.items[stack[depth - 1]];
            if (op.store_local != li.slot) li.stored |= @as(u16, 1) << op.store_local;
        }
        const info = loop_info(op, pc) orelse continue;
        const parent_end: u32 = if (depth > 0)
            t.loops.items[stack[depth - 1]].end
        else
            @intCast(t.ops.len + 1);
        const valid = info.end > pc + 1 and info.end <= t.ops.len and
            t.ops[info.end - 1] == .loop_end and depth < max_loops and info.end < parent_end;
        if (!valid) {
            t.bail_at[pc] = true;
            continue;
        }
        try t.loops.append(gpa, info);
        stack[depth] = @intCast(t.loops.items.len - 1);
        depth += 1;
    }
    assert(depth <= max_loops);
}

fn loop_info(op: GpuOp, pc: u32) ?LoopInfo {
    assert(pc < std.math.maxInt(u32));
    const out: LoopInfo = switch (op) {
        .loop_int => |l| .{ .pc = pc, .end = l.end, .mode = l.mode, .slot = l.slot, .kind = .ints },
        .loop_idx => |li| .{
            .pc = pc,
            .end = li.loop.end,
            .mode = li.loop.mode,
            .slot = li.loop.slot,
            .kind = .idx,
            .values = li.values,
        },
        .loop_set_bit => |ls| .{
            .pc = pc,
            .end = ls.loop.end,
            .mode = ls.loop.mode,
            .slot = ls.loop.slot,
            .kind = .set,
            .base = ls.base,
        },
        else => return null,
    };
    assert(out.pc == pc);
    return out;
}

const Effect = struct { pop: u8, push: u8 };

fn stack_effect(op: GpuOp) Effect {
    const e: Effect = switch (op) {
        .push, .load_local, .read_bit, .read_next_bit, .read_field => .{ .pop = 0, .push = 1 },
        .pop_count, .pop_rule, .test_mask_any, .test_mask_all => .{ .pop = 0, .push = 1 },
        .test_mask_none => .{ .pop = 0, .push = 1 },
        .at, .seq_len, .seq_head, .host_eval_scalar => .{ .pop = 0, .push = 1 },
        .drop, .store_local, .save_at, .assign_field, .patch_field => .{ .pop = 1, .push = 0 },
        .patch_bit_set_dyn, .seq_append, .guard_bail_if_false => .{ .pop = 1, .push = 0 },
        .emit_state_mult => .{ .pop = 1, .push = 0 },
        .jump_if_false, .jump_if_true, .loop_set_bit => .{ .pop = 1, .push = 0 },
        .dup => .{ .pop = 1, .push = 2 },
        .eq, .int_cmp, .int_add, .int_sub, .int_mul => .{ .pop = 2, .push = 1 },
        .int_div_floor, .int_mod => .{ .pop = 2, .push = 1 },
        .set_union, .set_inter, .set_diff, .set_subseteq => .{ .pop = 2, .push = 1 },
        .set_bit_test, .set_add_int, .set_rem_int => .{ .pop = 2, .push = 1 },
        .bool_not, .int_neg, .int_in_range, .int_in_bit_mask => .{ .pop = 1, .push = 1 },
        .int_in_slice => .{ .pop = 1, .push = 1 },
        .set_card, .seq_index, .fcn_index, .lut_lookup => .{ .pop = 1, .push = 1 },
        .except_update, .loop_int => .{ .pop = 2, .push = 0 },
        else => .{ .pop = 0, .push = 0 },
    };
    assert(e.pop <= 2);
    assert(e.push <= 2);
    return e;
}

fn merge_height(t: *Tape, target: u32, h: i32) Error!void {
    assert(target <= t.ops.len);
    assert(h >= 0 and h <= max_stack);
    const cur = t.in_h[target];
    if (cur < 0) {
        t.in_h[target] = h;
        return;
    }
    if (cur != h) return t.em.unsupported("tape stack heights disagree at a join point");
}

/// Static checks shared by every op kind; returns false when the op statically bails.
fn op_reachable_ok(t: *Tape, pc: u32, op: GpuOp, h: i32) bool {
    assert(pc < t.ops.len);
    assert(h >= 0);
    const e = stack_effect(op);
    if (h - @as(i32, e.pop) < t.floor_at(pc)) return false;
    if (h - @as(i32, e.pop) + @as(i32, e.push) > max_stack) return false;
    if (op == .bail) return false;
    if (op_writes(op) and !t.can_emit(pc)) return false;
    if (op_reads_current(op) and !t.current_ok()) return false;
    if ((op == .emit_state or op == .emit_state_mult) and !t.can_emit(pc)) return false;
    return true;
}

fn op_writes(op: GpuOp) bool {
    return switch (op) {
        .assign_field, .patch_field, .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => true,
        .patch_bit_set_dyn, .unchanged, .copy_unchanged, .mark_assigned, .except_update => true,
        .seq_tail, .seq_append, .seq_copy, .bool_pop_grid, .write_zero_mask => true,
        .host_write_place => true,
        else => false,
    };
}

fn op_reads_current(op: GpuOp) bool {
    return switch (op) {
        .pop_count, .pop_rule, .bool_pop_grid, .unchanged, .copy_unchanged => true,
        .test_mask_any, .test_mask_all, .test_mask_none => true,
        .read_bit, .host_eval_scalar, .host_write_place => true,
        .read_field => |rf| rf.source == .current,
        .seq_len, .seq_head, .seq_index => |sr| sr.source == .current,
        .fcn_index => |fr| fr.source == .current,
        else => false,
    };
}

fn analyze_op(t: *Tape, pc: u32) Error!void {
    const op = t.ops[pc];
    const h = t.in_h[pc];
    assert(h >= 0);
    assert(pc < t.ops.len);
    if (h > t.max_h) t.max_h = h;
    if (t.bail_at[pc] or !op_reachable_ok(t, pc, op, h)) {
        t.bail_at[pc] = true;
        return;
    }
    const e = stack_effect(op);
    const after = h - @as(i32, e.pop) + @as(i32, e.push);
    if (after > t.max_h) t.max_h = after;
    switch (op) {
        .jump => |target| try analyze_jump(t, pc, target, h, false),
        .jump_if_false, .jump_if_true => |target| try analyze_jump(t, pc, target, h - 1, true),
        .loop_int, .loop_idx, .loop_set_bit => try analyze_loop_begin(t, pc, h - @as(i32, e.pop)),
        .loop_end => try analyze_loop_end(t, pc, h),
        else => try merge_height(t, pc + 1, after),
    }
}

fn analyze_jump(t: *Tape, pc: u32, target: u32, h: i32, falls: bool) Error!void {
    assert(pc < t.ops.len);
    assert(h >= 0);
    if (falls) try merge_height(t, pc + 1, h);
    const k = t.ctx[pc];
    const bad_target = target < pc + 1 or target > t.ops.len or
        (k >= 0 and target >= t.loops.items[@intCast(k)].end);
    if (bad_target) {
        if (falls) return t.em.unsupported("conditional jump with a bail target");
        t.bail_at[pc] = true;
        return;
    }
    if (t.ctx[target] != k) return t.em.unsupported("jump into a nested loop body");
    try merge_height(t, target, h);
}

fn analyze_loop_begin(t: *Tape, pc: u32, h0: i32) Error!void {
    assert(pc < t.ops.len);
    assert(h0 >= 0);
    const li = find_loop(t, pc) orelse unreachable;
    const loop = &t.loops.items[li];
    if (loop.mode == .emit and !t.can_emit(pc)) {
        t.bail_at[pc] = true;
        return;
    }
    if (loop.kind == .idx and t.em.values_slice(loop.values) == null) {
        t.bail_at[pc] = true;
        return;
    }
    loop.h0 = h0;
    try merge_height(t, pc + 1, h0);
    try merge_height(t, loop.end, h0 + @intFromBool(loop.mode != .emit));
}

fn analyze_loop_end(t: *Tape, pc: u32, h: i32) Error!void {
    assert(pc < t.ops.len);
    assert(h >= 0);
    const k = t.ctx[pc];
    if (k < 0 or t.loops.items[@intCast(k)].end != pc + 1) {
        t.bail_at[pc] = true;
        return;
    }
    const loop = t.loops.items[@intCast(k)];
    const want = loop.h0 + @intFromBool(loop.mode != .emit);
    if (h != want) return t.em.unsupported("loop body leaves an unbalanced stack");
    try merge_height(t, pc + 1, want);
}

fn find_loop(t: *const Tape, pc: u32) ?usize {
    assert(pc < t.ops.len);
    assert(t.loops.items.len <= t.ops.len);
    for (t.loops.items, 0..) |l, i| {
        if (l.pc == pc) return i;
    }
    return null;
}

// ---------------------------------------------------------------------- tape emission

fn emit_tape_fn(t: *Tape, name: []const u8, entry: u32) Error!void {
    const w = t.em.w;
    assert(name.len > 0);
    assert(entry <= t.ops.len);
    try emit_tape_luts(t);
    if (t.is_action()) {
        try w.print(
            "static int {s}(Ctx *c) {{\n  AotShared *sh = c->sh; u32 wid = c->w->worker_id;\n" ++
                "  const u64 *cur = c->cur; (void)sh; (void)wid;\n",
            .{name},
        );
        try t.em.emit_action_guards(t.spec.action.?);
        try w.writeAll("  u64 os[L] = {0}, oa[L] = {0}; u64 lg = 0, ek = 0x");
        try w.print("{x}ull;\n  u32 ew = 0, em_ = 0; int r_ = 0; (void)r_; (void)em_;\n", .{
            gpu_ir.no_except_key,
        });
    } else {
        try w.print(
            "static int {s}(AotShared *sh, u32 wid, const u64 *cur, const u64 *nx, " ++
                "u64 k0, u64 *res) {{\n" ++
                "  (void)sh; (void)wid;\n",
            .{name},
        );
        try emit_pred_state(t);
    }
    try emit_tape_locals(t);
    if (entry != 0) try w.print("  goto L{d};\n", .{entry});
    var pc: u32 = entry;
    while (pc < t.ops.len) : (pc += 1) {
        if (t.in_h[pc] < 0 and !loop_end_live(t, pc)) continue;
        try w.print("L{d}:;\n", .{pc});
        if (t.bail_at[pc] and t.in_h[pc] >= 0) {
            try w.writeAll("  BAIL;\n");
            continue;
        }
        try emit_op(t, pc);
    }
    try emit_tape_end(t);
    try w.writeAll("bail:\n  return ST_BAIL;\n}\n");
}

/// A valid `loop_end` must be emitted whenever its loop runs (a disabled branch reaches it
/// even when the normal flow does not).
fn loop_end_live(t: *const Tape, pc: u32) bool {
    assert(pc < t.ops.len);
    assert(t.ctx.len == t.ops.len + 1);
    if (t.ops[pc] != .loop_end) return false;
    const k = t.ctx[pc];
    if (k < 0) return false;
    const loop = t.loops.items[@intCast(k)];
    return loop.end == pc + 1 and loop.h0 >= 0;
}

fn emit_pred_state(t: *Tape) Error!void {
    const w = t.em.w;
    assert(!t.is_action());
    assert(t.em.lanes >= 1);
    switch (t.spec.mode) {
        .implied => {
            try w.writeAll("  u64 os[L], oa[L]; for (u32 i = 0; i < L; i++) " ++
                "{ os[i] = nx[i]; oa[i] = AOT_SMASK[i]; }\n  u64 lg = AOT_REQ;\n");
        },
        else => try w.writeAll("  u64 os[L] = {0}, oa[L] = {0}; u64 lg = 0;\n"),
    }
    try w.writeAll("  u64 ek = 0; u32 ew = 0, em_ = 0; (void)nx; (void)k0; (void)ek; (void)ew;\n" ++
        "  (void)em_; (void)os; (void)oa; (void)lg; (void)cur;\n");
}

fn emit_tape_luts(t: *Tape) Error!void {
    assert(t.loops.items.len <= t.ops.len);
    assert(t.ops.len <= std.math.maxInt(u32));
    for (t.loops.items) |*l| {
        if (l.kind != .idx or l.h0 < 0) continue;
        const vals = t.em.values_slice(l.values).?;
        l.values.start = try t.em.emit_lut(vals);
    }
    for (t.ops, 0..) |op, pc| {
        if (t.in_h[pc] < 0 or t.bail_at[pc]) continue;
        if (op != .lut_lookup) continue;
        const vals = t.em.values_slice(op.lut_lookup) orelse {
            t.bail_at[pc] = true;
            continue;
        };
        t.lut_of[pc] = try t.em.emit_lut(vals);
    }
}

fn emit_tape_locals(t: *Tape) Error!void {
    const w = t.em.w;
    assert(t.max_h <= max_stack);
    assert(t.loops.items.len <= max_loops * 1024);
    try w.writeAll("  u64 atv = 0; u32 ath = 0, lm = 0; (void)atv; (void)ath; (void)lm;\n  u64");
    for (0..16) |i| try w.print("{s} l{d} = 0", .{ if (i == 0) "" else ",", i });
    try w.writeAll(";\n");
    for (0..16) |i| try w.print("  (void)l{d};", .{i});
    try w.writeAll("\n");
    if (t.spec.mode == .except_body) try w.writeAll("  l0 = k0; lm = 1u;\n");
    var h: i32 = 0;
    while (h <= t.max_h) : (h += 1) try w.print("  u64 s{d} = 0; (void)s{d};\n", .{ h, h });
    for (t.loops.items, 0..) |l, k| {
        if (l.h0 < 0) continue;
        try w.print(
            "  i64 f{d}_n = 0; i32 f{d}_l = 0; u64 f{d}_i = 0, f{d}_b = 0;\n" ++
                "  u64 f{d}_pv = 0, f{d}_av = 0;\n" ++
                "  u32 f{d}_ph = 0, f{d}_ah = 0, f{d}_st = 0, f{d}_pr = 0;\n" ++
                "  u64 f{d}_os[L], f{d}_oa[L], f{d}_lg = 0, f{d}_ek = 0; u32 f{d}_ew = 0;\n",
            .{ k, k, k, k, k, k, k, k, k, k, k, k, k, k, k },
        );
        try w.print("  (void)f{d}_n; (void)f{d}_l; (void)f{d}_i; (void)f{d}_b;\n" ++
            "  (void)f{d}_os; (void)f{d}_oa;\n", .{
            k, k, k, k, k, k,
        });
        for (0..16) |j| {
            if ((l.stored >> @intCast(j)) & 1 == 0) continue;
            try w.print("  u64 f{d}_sv{d} = 0;\n", .{ k, j });
        }
    }
}

fn emit_tape_end(t: *Tape) Error!void {
    const w = t.em.w;
    const end: usize = t.ops.len;
    assert(t.in_h.len == end + 1);
    try w.print("L{d}:;\n", .{end});
    const h = t.in_h[end];
    if (h < 0) {
        try w.writeAll("  BAIL;\n");
        return;
    }
    if (t.is_action()) {
        if (h != 0) try w.writeAll("  BAIL;\n");
        try w.writeAll("  if (em_ == 0u && (nzw(oa) || lg != 0u)) BAIL;\n  return 0;\n");
        return;
    }
    if (h != 1) {
        try w.writeAll("  BAIL;\n");
        return;
    }
    try w.writeAll("  *res = s0; return 0;\n");
    assert(h == 1);
}

fn emit_op(t: *Tape, pc: u32) Error!void {
    assert(pc < t.ops.len);
    const op = t.ops[pc];
    assert(!t.bail_at[pc] or op == .loop_end);
    if (op == .loop_end) return emit_loop_end(t, pc);
    const h: u32 = @intCast(t.in_h[pc]);
    switch (op) {
        .push => |v| try t.em.w.print("  s{d} = 0x{x}ull;\n", .{ h, v }),
        .drop => {},
        .dup => try t.em.w.print("  s{d} = s{d};\n", .{ h, h - 1 }),
        .load_local => |s| try t.em.w.print("  if (!((lm >> {d}u) & 1u)) BAIL; s{d} = l{d};\n", .{
            s, h, s,
        }),
        .store_local => |s| try emit_store_local(t, pc, s, h - 1),
        .at => try t.em.w.print("  if (!ath) BAIL; s{d} = atv;\n", .{h}),
        .save_at => try t.em.w.print("  atv = s{d}; ath = 1u;\n", .{h - 1}),
        .loop_int, .loop_idx, .loop_set_bit => try emit_loop_begin(t, pc, h),
        .loop_end => try emit_loop_end(t, pc),
        .jump, .jump_if_false, .jump_if_true, .guard_bail_if_false => try emit_control(t, pc, h),
        .emit_state => try emit_emit_state(t, null),
        .emit_state_mult => try emit_emit_state(t, h - 1),
        .host_eval_scalar => |rid| try t.em.w.print(
            "  if (!sh->host_eval || sh->host_eval(sh->host_ctx, wid, {d}u, cur, 0, 0, &s{d}))" ++
                " BAIL;\n",
            .{ rid, h },
        ),
        .host_write_place => |rid| try t.em.w.print(
            "  if (!sh->host_eval || sh->host_eval(sh->host_ctx, wid, {d}u, cur, os, oa, 0))" ++
                " BAIL;\n",
            .{rid},
        ),
        .bail => try t.em.w.writeAll("  BAIL;\n"),
        else => try emit_value_op(t, pc, h),
    }
}

fn emit_store_local(t: *Tape, pc: u32, slot: u4, src: u32) Error!void {
    const w = t.em.w;
    assert(pc < t.ops.len);
    assert(src < 64);
    const k = t.ctx[pc];
    const bit = @as(u32, 1) << slot;
    if (k >= 0 and t.loops.items[@intCast(k)].slot != slot) {
        try w.print(
            "  if (!(f{d}_st & {d}u)) {{ f{d}_st |= {d}u;\n" ++
                "    if (lm & {d}u) {{ f{d}_pr |= {d}u; f{d}_sv{d} = l{d}; }} }}\n",
            .{ k, bit, k, bit, bit, k, bit, k, slot, slot },
        );
    }
    try w.print("  l{d} = s{d}; lm |= {d}u;\n", .{ slot, src, bit });
}

fn emit_control(t: *Tape, pc: u32, h: u32) Error!void {
    const w = t.em.w;
    const op = t.ops[pc];
    assert(pc < t.ops.len);
    assert(h >= 1 or op == .jump);
    switch (op) {
        .jump => |target| try w.print("  goto L{d};\n", .{target}),
        .jump_if_false => |target| try w.print(
            "  {{ u32 b_; ASBOOL(b_, s{d}); if (!b_) goto L{d}; }}\n",
            .{ h - 1, target },
        ),
        .jump_if_true => |target| try w.print(
            "  {{ u32 b_; ASBOOL(b_, s{d}); if (b_) goto L{d}; }}\n",
            .{ h - 1, target },
        ),
        .guard_bail_if_false => {
            try w.print("  {{ u32 b_; ASBOOL(b_, s{d}); if (!b_) ", .{h - 1});
            try emit_disable(t, pc);
            try w.writeAll(" }\n");
        },
        else => unreachable,
    }
}

/// `disable_branch`: leave the action (top level) or skip to the innermost emit loop's end.
fn emit_disable(t: *Tape, pc: u32) Error!void {
    const w = t.em.w;
    assert(pc < t.ops.len);
    assert(t.ctx.len > pc);
    if (!t.can_emit(pc)) return w.writeAll("BAIL;");
    const k = t.ctx[pc];
    if (k < 0) return w.writeAll("return 0;");
    const loop = t.loops.items[@intCast(k)];
    assert(loop.mode == .emit);
    try w.print("goto L{d};", .{loop.end - 1});
}

fn emit_emit_state(t: *Tape, mult_slot: ?u32) Error!void {
    const w = t.em.w;
    const act = t.spec.action.?;
    const prog = t.em.prog;
    assert(t.is_action());
    try w.writeAll("  if (!eqw(oa, AOT_SMASK)) BAIL;\n  if ((lg & AOT_REQ) != AOT_REQ) BAIL;\n");
    try w.print("  {{ u64 im_ = 0x{x}ull; i32 ev_ = -1;\n", .{act.inv_mask});
    if (prog.trusted_domains and prog.invariants.len <= 64 and
        act.except_layout != null and act.except_inv_mask != 0)
    {
        try w.print("    if (ew <= 1u) {{\n" ++
            "      if (ew == 1u && exc_chk(sh, wid, os, {d}u, ek, 0x{x}ull, &ev_)) BAIL;\n", .{
            act.except_layout.?, act.except_inv_mask,
        });
        if (act.inv_mask == gpu_ir.all_invariants) {
            const n = prog.invariants.len;
            const all: u64 = if (n >= 64) gpu_ir.all_invariants else ir.mask64(@intCast(n));
            try w.print("      im_ = 0x{x}ull;\n", .{all});
        }
        try w.print("      im_ &= ~0x{x}ull;\n    }}\n", .{act.except_inv_mask});
    }
    if (mult_slot) |ms| {
        try w.print(
            "    if (s{d} > 0u) {{ r_ = cand(c, os, {d}u, im_, ev_, s{d});\n" ++
                "      if (r_) return r_; em_++; }} }}\n",
            .{ ms, act.action_id, ms },
        );
    } else {
        try w.print(
            "    r_ = cand(c, os, {d}u, im_, ev_, 1ull); if (r_) return r_; em_++; }}\n",
            .{act.action_id},
        );
    }
    assert(t.em.lanes >= 1);
}

fn emit_loop_next(t: *Tape, k: usize) Error!void {
    const w = t.em.w;
    const l = t.loops.items[k];
    assert(l.h0 >= 0);
    try w.writeAll("    u32 hv_ = 0; u64 fv_ = 0;\n");
    switch (l.kind) {
        .ints => try w.print(
            "    if (f{d}_n <= (i64)f{d}_l) {{ fv_ = INTV(f{d}_n); f{d}_n++; hv_ = 1u; }}\n",
            .{ k, k, k, k },
        ),
        .idx => try w.print(
            "    if (f{d}_i < {d}ull) {{ fv_ = LUT{d}[f{d}_i]; f{d}_i++; hv_ = 1u; }}\n",
            .{ k, l.values.len, l.values.start, k, k },
        ),
        .set => {
            try w.print("    if (f{d}_b) {{ u32 bt_ = (u32)__builtin_ctzll(f{d}_b);\n" ++
                "      f{d}_b &= f{d}_b - 1u;\n" ++
                "      i64 rv_ = (i64)", .{ k, k, k, k });
            try t.em.print_i32(l.base);
            try w.writeAll(" + (i64)bt_;\n" ++
                "      if (rv_ > 2147483647LL) BAIL; fv_ = INTV(rv_); hv_ = 1u; }\n");
        },
    }
    assert(l.end > l.pc);
}

fn emit_loop_begin(t: *Tape, pc: u32, h: u32) Error!void {
    assert(t.ops[pc] == .loop_int or t.ops[pc] == .loop_idx or t.ops[pc] == .loop_set_bit);
    const w = t.em.w;
    const k = find_loop(t, pc).?;
    const l = t.loops.items[k];
    assert(l.h0 >= 0);
    const h0: u32 = @intCast(l.h0);
    try w.writeAll("  {\n");
    switch (l.kind) {
        .ints => try w.print("    i32 hi_, lo_; ASINT(hi_, s{d}); ASINT(lo_, s{d});\n" ++
            "    f{d}_n = lo_; f{d}_l = hi_;\n", .{
            h - 1, h - 2, k, k,
        }),
        .idx => try w.print("    f{d}_i = 0;\n", .{k}),
        .set => try w.print("    f{d}_b = s{d};\n", .{ k, h - 1 }),
    }
    try emit_loop_next(t, k);
    try w.writeAll("    if (!hv_) { ");
    if (l.mode != .emit) try w.print("s{d} = {d}u; ", .{ h0, @intFromBool(l.mode == .all) });
    try w.print("goto L{d}; }}\n", .{l.end});
    try w.print(
        "    f{d}_ph = (lm >> {d}u) & 1u; f{d}_pv = l{d}; f{d}_av = atv; f{d}_ah = ath;\n" ++
            "    f{d}_st = 0; f{d}_pr = 0;\n",
        .{ k, l.slot, k, l.slot, k, k, k, k },
    );
    if (l.mode == .emit) {
        try w.print(
            "    for (u32 i = 0; i < L; i++) {{ f{d}_os[i] = os[i]; f{d}_oa[i] = oa[i]; }}\n" ++
                "    f{d}_lg = lg; f{d}_ek = ek; f{d}_ew = ew;\n",
            .{ k, k, k, k, k },
        );
    }
    try w.print("    l{d} = fv_; lm |= {d}u;\n  }}\n", .{ l.slot, @as(u32, 1) << l.slot });
}

fn emit_loop_end(t: *Tape, pc: u32) Error!void {
    const w = t.em.w;
    const k: usize = @intCast(t.ctx[pc]);
    const l = t.loops.items[k];
    assert(l.end == pc + 1);
    assert(l.h0 >= 0);
    const h0: u32 = @intCast(l.h0);
    try w.writeAll("  {\n    u32 pd_ = 0; (void)pd_;\n");
    if (l.mode != .emit) try w.print("    ASBOOL(pd_, s{d});\n", .{h0});
    try w.print("    if (f{d}_st) {{ lm &= ~f{d}_st; lm |= f{d}_pr;\n", .{ k, k, k });
    for (0..16) |j| {
        if ((l.stored >> @intCast(j)) & 1 == 0) continue;
        try w.print("      if ((f{d}_pr >> {d}u) & 1u) l{d} = f{d}_sv{d};\n", .{ k, j, j, k, j });
    }
    try w.print("      f{d}_st = 0; f{d}_pr = 0; }}\n    atv = f{d}_av; ath = f{d}_ah;\n", .{
        k, k, k, k,
    });
    if (l.mode == .emit) {
        try w.print(
            "    for (u32 i = 0; i < L; i++) {{ os[i] = f{d}_os[i]; oa[i] = f{d}_oa[i]; }}\n" ++
                "    lg = f{d}_lg; ek = f{d}_ek; ew = f{d}_ew;\n",
            .{ k, k, k, k, k },
        );
    }
    const short: []const u8 = switch (l.mode) {
        .emit => "0u",
        .all => "(pd_ == 0u)",
        .any => "(pd_ == 1u)",
    };
    try w.print("    u32 sh_ = {s};\n    if (!sh_) {{\n", .{short});
    try emit_loop_next(t, k);
    try w.print("      if (hv_) {{ l{d} = fv_; goto L{d}; }}\n    }}\n", .{ l.slot, l.pc + 1 });
    try w.print("    if (f{d}_ph) l{d} = f{d}_pv; else lm &= ~{d}u;\n", .{
        k, l.slot, k, @as(u32, 1) << l.slot,
    });
    if (l.mode != .emit) {
        try w.print("    s{d} = sh_ ? pd_ : {d}u;\n", .{ h0, @intFromBool(l.mode == .all) });
    }
    try w.writeAll("  }\n");
}

// ---------------------------------------------------------------------- value ops

fn emit_value_op(t: *Tape, pc: u32, h: u32) Error!void {
    const op = t.ops[pc];
    assert(pc < t.ops.len);
    assert(h <= max_stack);
    switch (op) {
        .eq, .bool_not, .int_cmp, .int_in_range, .int_in_bit_mask, .int_in_slice => {
            try emit_logic_op(t, op, h);
        },
        .int_add, .int_sub, .int_mul, .int_div_floor, .int_mod, .int_neg => {
            try emit_arith_op(t, op, h);
        },
        .set_union, .set_inter, .set_diff, .set_subseteq, .set_card => try emit_set_op(t, op, h),
        .set_bit_test, .set_add_int, .set_rem_int => |dom| try emit_set_elem(t, op, dom, h),
        .read_bit, .read_next_bit, .read_field => try emit_read_op(t, op, h),
        .pop_count, .pop_rule, .test_mask_any, .test_mask_all, .test_mask_none => {
            try emit_word_test(t, op, h);
        },
        .lut_lookup => |r| try emit_lut_lookup(t, pc, r, h),
        .seq_len, .seq_head, .seq_index => |r| try emit_seq_read(t, op, r, h),
        .seq_tail, .seq_append => |sw| try emit_seq_write(t, op, sw, h),
        .seq_copy => |sw| try emit_seq_copy(t, sw),
        .fcn_index => |r| try emit_fcn_index(t, r, h),
        .except_update => |layout| try emit_except_update(t, layout, h),
        else => try emit_write_op(t, op, h),
    }
}

fn emit_logic_op(t: *Tape, op: GpuOp, h: u32) Error!void {
    const w = t.em.w;
    assert(h >= 1);
    assert(t.ops.len > 0);
    switch (op) {
        .eq => try w.print("  s{d} = (s{d} == s{d});\n", .{ h - 2, h - 2, h - 1 }),
        .bool_not => try w.print("  {{ u32 b_; ASBOOL(b_, s{d}); s{d} = !b_; }}\n", .{
            h - 1,
            h - 1,
        }),
        .int_cmp => |c| try w.print(
            "  {{ i32 a_, b_; ASINT(b_, s{d}); ASINT(a_, s{d}); s{d} = (a_ {s} b_); }}\n",
            .{ h - 1, h - 2, h - 2, cmp_text(c) },
        ),
        .int_in_range => |r| {
            try w.print("  {{ i32 v_; ASINT(v_, s{d}); s{d} = (v_ >= ", .{ h - 1, h - 1 });
            try t.em.print_i32(r.lo);
            try w.writeAll(" && v_ <= ");
            try t.em.print_i32(r.hi);
            try w.writeAll("); }\n");
        },
        .int_in_bit_mask => |m| {
            try w.print("  {{ i32 v_; ASINT(v_, s{d}); s{d} = (smb(v_, ", .{ h - 1, h - 1 });
            try t.em.print_i32(m.base);
            try w.print(") & 0x{x}ull) != 0; }}\n", .{m.mask});
        },
        .int_in_slice => |r| try emit_int_in_slice(t, r, h),
        else => unreachable,
    }
}

fn emit_int_in_slice(t: *Tape, r: ir.Range, h: u32) Error!void {
    const w = t.em.w;
    assert(h >= 1);
    const codes = t.em.values_slice(r) orelse return w.writeAll("  BAIL;\n");
    assert(codes.len == r.len);
    try w.print("  {{ i32 v_; u64 r_ = 0; ASINT(v_, s{d});\n", .{h - 1});
    for (codes) |code| {
        const signed: i64 = @bitCast(code);
        const narrow = std.math.cast(i32, signed) orelse {
            try w.writeAll("    if (!r_) BAIL;\n");
            break;
        };
        try w.writeAll("    if (!r_ && v_ == ");
        try t.em.print_i32(narrow);
        try w.writeAll(") r_ = 1;\n");
    }
    try w.print("    s{d} = r_; }}\n", .{h - 1});
}

fn emit_arith_op(t: *Tape, op: GpuOp, h: u32) Error!void {
    const w = t.em.w;
    assert(h >= 1);
    assert(t.ops.len > 0);
    if (op == .int_neg) {
        try w.print("  {{ i32 b_; ASINT(b_, s{d}); i64 r_ = -(i64)b_;\n" ++
            "    if (r_ > 2147483647LL) BAIL; s{d} = INTV(r_); }}\n", .{ h - 1, h - 1 });
        return;
    }
    try w.print("  {{ i32 a_, b_; i64 r_; ASINT(b_, s{d}); ASINT(a_, s{d});\n", .{ h - 1, h - 2 });
    switch (op) {
        .int_add => try w.writeAll("    r_ = (i64)a_ + (i64)b_;\n"),
        .int_sub => try w.writeAll("    r_ = (i64)a_ - (i64)b_;\n"),
        .int_mul => try w.writeAll("    r_ = (i64)a_ * (i64)b_;\n"),
        .int_div_floor => try w.writeAll("    if (b_ == 0) BAIL; r_ = (i64)a_ / (i64)b_;\n" ++
            "    if (((i64)a_ % (i64)b_ != 0) && ((a_ < 0) != (b_ < 0))) r_ -= 1;\n"),
        .int_mod => try w.writeAll("    if (b_ <= 0) BAIL; r_ = (i64)a_ % (i64)b_;\n" ++
            "    if (r_ < 0) r_ += (i64)b_;\n"),
        else => unreachable,
    }
    try w.print("    if (r_ < -2147483647LL - 1 || r_ > 2147483647LL) BAIL;\n" ++
        "    s{d} = INTV(r_); }}\n", .{
        h - 2,
    });
}

fn emit_set_op(t: *Tape, op: GpuOp, h: u32) Error!void {
    const w = t.em.w;
    assert(h >= 1);
    assert(t.ops.len > 0);
    switch (op) {
        .set_union => try w.print("  s{d} = s{d} | s{d};\n", .{ h - 2, h - 2, h - 1 }),
        .set_inter => try w.print("  s{d} = s{d} & s{d};\n", .{ h - 2, h - 2, h - 1 }),
        .set_diff => try w.print("  s{d} = s{d} & ~s{d};\n", .{ h - 2, h - 2, h - 1 }),
        .set_subseteq => try w.print("  s{d} = ((s{d} & ~s{d}) == 0);\n", .{ h - 2, h - 2, h - 1 }),
        .set_card => try w.print("  s{d} = (u64)__builtin_popcountll(s{d});\n", .{ h - 1, h - 1 }),
        else => unreachable,
    }
}

fn emit_set_elem(t: *Tape, op: GpuOp, dom: ir.IntRange, h: u32) Error!void {
    const w = t.em.w;
    assert(h >= 2);
    assert(t.ops.len > 0);
    if (@as(i64, dom.hi) - dom.lo >= 64 or dom.lo > dom.hi) return w.writeAll("  BAIL;\n");
    try w.print("  {{ i32 v_; ASINT(v_, s{d}); u64 set_ = s{d}; u64 b_ = (v_ <= ", .{
        h - 1,
        h - 2,
    });
    try t.em.print_i32(dom.hi);
    try w.writeAll(") ? smb(v_, ");
    try t.em.print_i32(dom.lo);
    try w.writeAll(") : 0;\n");
    switch (op) {
        .set_bit_test => try w.print("    s{d} = (set_ & b_) != 0; }}\n", .{h - 2}),
        .set_add_int => try w.print("    if (!b_) BAIL; s{d} = set_ | b_; }}\n", .{h - 2}),
        .set_rem_int => try w.print("    s{d} = set_ & ~b_; }}\n", .{h - 2}),
        else => unreachable,
    }
}

/// `read_field(src, f)` into stack slot `dst` (static field validity checked by the caller).
fn emit_field_read(t: *Tape, src: ir.StateSource, f: ir.Field, dst: []const u8) Error!void {
    const w = t.em.w;
    assert(f.width <= 64);
    assert(dst.len > 0);
    try w.writeAll("  { u64 v_; ");
    if (src == .next) {
        try w.print("if (!nxok(oa, {d}u, {d}u)) BAIL; ", .{ f.offset, f.width });
        if (f.width == 0) {
            if (f.assignment) |slot| try w.print("if (!((lg >> {d}u) & 1ull)) BAIL; ", .{slot});
        }
    }
    try w.print("if (rdf({s}, {d}u, {d}u, 0x{x}ull, ", .{
        if (src == .next) "os" else "cur", f.offset, f.width, f.max_code,
    });
    try t.em.base_args(f);
    try w.print(", &v_)) BAIL; {s} = v_; }}\n", .{dst});
}

fn emit_read_op(t: *Tape, op: GpuOp, h: u32) Error!void {
    var buf: [8]u8 = undefined;
    const dst = std.fmt.bufPrint(&buf, "s{d}", .{h}) catch unreachable;
    assert(h < max_stack);
    const rf: ir.FieldRead = switch (op) {
        .read_bit => |b| .{ .field = .{ .offset = b, .width = 1 } },
        .read_next_bit => |b| .{ .field = .{ .offset = b, .width = 1 }, .source = .next },
        .read_field => |r| r,
        else => unreachable,
    };
    if (!t.em.field_valid(rf.field)) return t.em.w.writeAll("  BAIL;\n");
    assert(rf.field.width <= 64);
    try emit_field_read(t, rf.source, rf.field, dst);
}

fn emit_word_test(t: *Tape, op: GpuOp, h: u32) Error!void {
    const w = t.em.w;
    assert(h < max_stack);
    assert(t.ops.len > 0);
    var buf: [8]u8 = undefined;
    const dst = std.fmt.bufPrint(&buf, "s{d}", .{h}) catch unreachable;
    switch (op) {
        .pop_count => |m| {
            try w.print("  s{d} = popc_and(cur, ", .{h});
            try t.em.word_lit(m);
            try w.writeAll(");\n");
        },
        .pop_rule => |r| {
            try w.writeAll("  { u32 a_ = 0;\n");
            try t.em.emit_pop_rule(r, "a_", "BAIL");
            try w.print("  {s} = a_; }}\n", .{dst});
        },
        .test_mask_any, .test_mask_all, .test_mask_none => |m| {
            const f: []const u8 = switch (op) {
                .test_mask_any => "anyand",
                .test_mask_all => "allm",
                else => "nonem",
            };
            try w.print("  s{d} = (u64){s}(cur, ", .{ h, f });
            try t.em.word_lit(m);
            try w.writeAll(");\n");
        },
        else => unreachable,
    }
}

fn emit_lut_lookup(t: *Tape, pc: u32, r: ir.Range, h: u32) Error!void {
    const w = t.em.w;
    assert(h >= 1);
    assert(pc < t.ops.len);
    const vals = t.em.values_slice(r) orelse return w.writeAll("  BAIL;\n");
    const lut = t.lut_of[pc];
    if (lut == std.math.maxInt(u32)) return w.writeAll("  BAIL;\n");
    try w.print("  {{ u64 i_ = s{d}; if (i_ >= {d}ull) BAIL; s{d} = LUT{d}[i_]; }}\n", .{
        h - 1, vals.len, h - 1, lut,
    });
}

fn emit_seq_read(t: *Tape, op: GpuOp, r: ir.SequenceRead, h: u32) Error!void {
    assert(op == .seq_len or op == .seq_head or op == .seq_index);
    const w = t.em.w;
    const seqs = t.em.prog.sequences;
    assert(h < max_stack);
    if (r.layout >= seqs.len) return w.writeAll("  BAIL;\n");
    const seq = seqs[r.layout];
    if (!t.em.field_valid(seq.len)) return w.writeAll("  BAIL;\n");
    try w.writeAll("  { u64 n_ = 0;\n");
    try emit_field_read(t, r.source, seq.len, "n_");
    try w.print("    if (n_ > {d}ull) BAIL;\n", .{seq.capacity});
    switch (op) {
        .seq_len => try w.print("    s{d} = n_;\n", .{h}),
        .seq_head => {
            try w.writeAll("    if (n_ < 1u) BAIL;\n");
            if (seq.capacity == 0 or !t.em.field_valid(seq.first)) {
                try w.writeAll("    BAIL;\n");
            } else {
                var buf: [8]u8 = undefined;
                const dst = std.fmt.bufPrint(&buf, "s{d}", .{h}) catch unreachable;
                try emit_field_read(t, r.source, seq.first, dst);
            }
        },
        .seq_index => {
            try w.print("    i32 ix_; ASINT(ix_, s{d});\n" ++
                "    if (ix_ < 1 || (u64)ix_ > n_) BAIL;\n", .{h - 1});
            try emit_dyn_read(t, r.source, seq.first, seq_stride(seq), "(u64)(ix_ - 1)", h - 1);
        },
        else => unreachable,
    }
    try w.writeAll("  }\n");
}

fn seq_stride(s: ir.Sequence) u32 {
    const stride: u32 = if (s.stride == 0) s.first.width else s.stride;
    assert(s.first.width <= 64);
    assert(stride >= s.first.width);
    return stride;
}

/// Reads element `idx_expr` of a strided field array (`indexed_field` + `read_field`).
fn emit_dyn_read(
    t: *Tape,
    src: ir.StateSource,
    first: ir.Field,
    stride: u32,
    idx_expr: []const u8,
    dst: u32,
) Error!void {
    const w = t.em.w;
    assert(idx_expr.len > 0);
    assert(dst < max_stack);
    try w.print("    {{ u64 o_ = {d}ull + ({s}) * {d}ull; if (o_ > 65535u) BAIL;\n", .{
        first.offset, idx_expr, stride,
    });
    if (src == .next and first.width == 0) {
        if (first.assignment) |slot| {
            try w.print("      if (!((lg >> {d}u) & 1ull)) BAIL;\n", .{slot});
        }
    }
    try w.print("      u64 v_; if (rdx({s}, {s}, (u32)o_, {d}u, 0x{x}ull, ", .{
        if (src == .next) "os" else "cur",
        if (src == .next) "oa" else "(const u64 *)0",
        first.width,
        first.max_code,
    });
    try t.em.base_args(first);
    try w.print(", &v_)) BAIL; s{d} = v_; }}\n", .{dst});
}

/// `function_field`: computes C local `o_` (bit offset) of entry `key_slot` or bails.
fn emit_fcn_offset(t: *Tape, fcn: ir.Function, key_slot: u32) Error!bool {
    const w = t.em.w;
    assert(key_slot < max_stack);
    if (fcn.count == 0) return false;
    const stride: u32 = if (fcn.stride == 0) fcn.first.width else fcn.stride;
    try w.writeAll("    u64 ix_ = 0;\n");
    if (fcn.keys) |kr| {
        const keys = t.em.values_slice(kr) orelse return false;
        if (keys.len != fcn.count) return false;
        try w.print("    switch (s{d}) {{\n", .{key_slot});
        for (keys, 0..) |k, i| {
            if (std.mem.indexOfScalar(u64, keys[0..i], k) != null) continue;
            try w.print("    case 0x{x}ull: ix_ = {d}; break;\n", .{ k, i });
        }
        try w.writeAll("    default: BAIL;\n    }\n");
    } else {
        try w.print("    {{ i32 k_; ASINT(k_, s{d}); i64 d_ = (i64)k_ - (i64)", .{key_slot});
        try t.em.print_i32(fcn.key_base);
        try w.print("; if (d_ < 0 || d_ >= {d}LL) BAIL; ix_ = (u64)d_; }}\n", .{fcn.count});
    }
    try w.print("    u64 o_ = {d}ull + ix_ * {d}ull; if (o_ > 65535u) BAIL;\n", .{
        fcn.first.offset, stride,
    });
    assert(fcn.count > 0);
    return true;
}

fn emit_fcn_index(t: *Tape, r: ir.FunctionRead, h: u32) Error!void {
    assert(t.ops.len > 0);
    const w = t.em.w;
    const fns = t.em.prog.functions;
    assert(h >= 1);
    if (r.layout >= fns.len) return w.writeAll("  BAIL;\n");
    const fcn = fns[r.layout];
    try w.writeAll("  {\n");
    if (!try emit_fcn_offset(t, fcn, h - 1)) {
        try w.writeAll("    BAIL;\n  }\n");
        return;
    }
    if (r.source == .next and fcn.first.width == 0) {
        if (fcn.first.assignment) |slot| {
            try w.print("    if (!((lg >> {d}u) & 1ull)) BAIL;\n", .{slot});
        }
    }
    try w.print("    u64 v_; if (rdx({s}, {s}, (u32)o_, {d}u, 0x{x}ull, ", .{
        if (r.source == .next) "os" else "cur",
        if (r.source == .next) "oa" else "(const u64 *)0",
        fcn.first.width,
        fcn.first.max_code,
    });
    try t.em.base_args(fcn.first);
    try w.print(", &v_)) BAIL; s{d} = v_;\n  }}\n", .{h - 1});
}

fn emit_except_update(t: *Tape, layout: u32, h: u32) Error!void {
    assert(t.is_action());
    const w = t.em.w;
    const fns = t.em.prog.functions;
    assert(h >= 2);
    if (layout >= fns.len) return w.writeAll("  BAIL;\n");
    const fcn = fns[layout];
    try w.writeAll("  {\n");
    if (!try emit_fcn_offset(t, fcn, h - 2)) {
        try w.writeAll("    BAIL;\n  }\n");
        return;
    }
    try w.print("    if (wrx(os, oa, (u32)o_, {d}u, 0x{x}ull, ", .{
        fcn.first.width,
        fcn.first.max_code,
    });
    try t.em.base_args(fcn.first);
    try w.print(", s{d}, 1)) BAIL;\n", .{h - 1});
    if (fcn.first.assignment) |slot| try w.print("    lg |= 1ull << {d}u;\n", .{slot});
    const act = t.spec.action.?;
    if (act.except_layout) |tracked| {
        if (tracked == layout) {
            try w.print("    if (ew == 0u) {{ ek = s{d}; ew = 1u; }} else ew = 2u;\n", .{h - 2});
        }
    }
    try w.writeAll("  }\n");
}

/// `sequence_write` (tail/append): reads into `vals_`, then rewrites the target layout.
fn emit_seq_write(t: *Tape, op: GpuOp, sw: ir.SequenceWrite, h: u32) Error!void {
    const w = t.em.w;
    const seqs = t.em.prog.sequences;
    assert(t.is_action());
    if (sw.to >= seqs.len or sw.from.layout >= seqs.len) return w.writeAll("  BAIL;\n");
    const src = seqs[sw.from.layout];
    const dst = seqs[sw.to];
    if (!t.em.field_valid(src.len) or !t.em.field_valid(dst.len)) return w.writeAll("  BAIL;\n");
    const append = op == .seq_append;
    try w.writeAll("  { u64 n_ = 0, nn_, vals_[64];\n");
    try emit_field_read(t, sw.from.source, src.len, "n_");
    try w.print("    if (n_ > {d}ull) BAIL;\n", .{src.capacity});
    if (append) {
        try w.writeAll("    nn_ = n_ + 1u;\n");
    } else {
        try w.writeAll("    if (n_ == 0u) BAIL; nn_ = n_ - 1u;\n");
    }
    try w.print("    if (nn_ > {d}ull || nn_ > 64u) BAIL;\n", .{dst.capacity});
    try w.print("    for (u64 i_ = 0; i_ < {s}; i_++) {{\n", .{if (append) "n_" else "nn_"});
    try emit_elem_read(t, sw.from.source, src, if (append) "i_" else "(i_ + 1u)");
    try w.writeAll("      vals_[i_] = ev_;\n    }\n");
    if (append) try w.print("    vals_[n_] = s{d};\n", .{h - 1});
    try emit_seq_rewrite(t, dst, sw.patch, "nn_");
    try w.writeAll("  }\n");
    assert(h <= max_stack);
}

fn emit_seq_copy(t: *Tape, sw: ir.SequenceWrite) Error!void {
    assert(t.ops.len > 0);
    const w = t.em.w;
    const seqs = t.em.prog.sequences;
    assert(t.is_action());
    if (sw.to >= seqs.len or sw.from.layout >= seqs.len) return w.writeAll("  BAIL;\n");
    const src = seqs[sw.from.layout];
    const dst = seqs[sw.to];
    if (!t.em.field_valid(src.len) or !t.em.field_valid(dst.len)) return w.writeAll("  BAIL;\n");
    try w.writeAll("  { u64 n_ = 0;\n");
    try emit_field_read(t, sw.from.source, src.len, "n_");
    try w.print("    if (n_ > {d}ull) BAIL;\n    if (n_ > {d}ull) BAIL;\n", .{
        src.capacity, dst.capacity,
    });
    try emit_field_write_dyn_len(t, dst.len, "n_", sw.patch);
    try w.print("    for (u64 i_ = 0; i_ < {d}ull; i_++) {{\n", .{dst.capacity});
    try w.print("      u64 d_ = {d}ull + i_ * {d}ull; if (d_ > 65535u) BAIL;\n", .{
        dst.first.offset, seq_stride(dst),
    });
    try w.writeAll("      if (i_ < n_) {\n");
    try emit_elem_read(t, sw.from.source, src, "i_");
    try emit_elem_write(t, dst.first, "ev_", sw.patch);
    try w.print("      }} else if (wzx(os, oa, (u32)d_, {d}u, {d})) BAIL;\n    }}\n  }}\n", .{
        dst.first.width, @intFromBool(sw.patch),
    });
}

/// Reads sequence element `idx` (C expression) of `seq` into C local `ev_`.
fn emit_elem_read(
    t: *Tape,
    src_kind: ir.StateSource,
    seq: ir.Sequence,
    idx: []const u8,
) Error!void {
    const w = t.em.w;
    assert(idx.len > 0);
    assert(seq.first.width <= 64);
    try w.print("      u64 ev_; {{ u64 so_ = {d}ull + ({s}) * {d}ull; if (so_ > 65535u) BAIL;\n", .{
        seq.first.offset, idx, seq_stride(seq),
    });
    if (src_kind == .next and seq.first.width == 0) {
        if (seq.first.assignment) |slot| {
            try w.print("        if (!((lg >> {d}u) & 1ull)) BAIL;\n", .{slot});
        }
    }
    try w.print("        if (rdx({s}, {s}, (u32)so_, {d}u, 0x{x}ull, ", .{
        if (src_kind == .next) "os" else "cur",
        if (src_kind == .next) "oa" else "(const u64 *)0",
        seq.first.width,
        seq.first.max_code,
    });
    try t.em.base_args(seq.first);
    try w.writeAll(", &ev_)) BAIL; }\n");
}

/// `assign_field` of a strided element at C offset `d_` with C value `val`.
fn emit_elem_write(t: *Tape, first: ir.Field, val: []const u8, patch: bool) Error!void {
    const w = t.em.w;
    assert(val.len > 0);
    assert(first.width <= 64);
    try w.print("        if (wrx(os, oa, (u32)d_, {d}u, 0x{x}ull, ", .{
        first.width,
        first.max_code,
    });
    try t.em.base_args(first);
    try w.print(", {s}, {d})) BAIL;\n", .{ val, @intFromBool(patch) });
    if (first.assignment) |slot| try w.print("        lg |= 1ull << {d}u;\n", .{slot});
}

fn emit_field_write_dyn_len(t: *Tape, f: ir.Field, val: []const u8, patch: bool) Error!void {
    const w = t.em.w;
    assert(val.len > 0);
    assert(t.em.field_valid(f));
    if (!t.em.field_in_state(f)) return w.writeAll("    BAIL;\n");
    try w.print("    if (wrf(os, oa, {d}u, {d}u, 0x{x}ull, ", .{ f.offset, f.width, f.max_code });
    try t.em.base_args(f);
    try w.print(", {s}, {d})) BAIL;\n", .{ val, @intFromBool(patch) });
    if (f.assignment) |slot| try w.print("    lg |= 1ull << {d}u;\n", .{slot});
}

/// Writes the new length and every element slot of `dst` from `vals_` (zero past `len`).
fn emit_seq_rewrite(t: *Tape, dst: ir.Sequence, patch: bool, len: []const u8) Error!void {
    const w = t.em.w;
    assert(len.len > 0);
    assert(dst.first.width <= 64);
    try emit_field_write_dyn_len(t, dst.len, len, patch);
    try w.print("    for (u64 i_ = 0; i_ < {d}ull; i_++) {{\n", .{dst.capacity});
    try w.print("      u64 d_ = {d}ull + i_ * {d}ull; if (d_ > 65535u) BAIL;\n", .{
        dst.first.offset, seq_stride(dst),
    });
    try w.print("      if (i_ < {s}) {{\n", .{len});
    try emit_elem_write(t, dst.first, "vals_[i_]", patch);
    try w.print("      }} else if (wzx(os, oa, (u32)d_, {d}u, {d})) BAIL;\n    }}\n", .{
        dst.first.width, @intFromBool(patch),
    });
}

fn emit_write_op(t: *Tape, op: GpuOp, h: u32) Error!void {
    const w = t.em.w;
    assert(t.is_action());
    assert(h <= max_stack);
    switch (op) {
        .assign_field, .patch_field => |f| {
            if (!t.em.field_valid(f) or !t.em.field_in_state(f)) return w.writeAll("  BAIL;\n");
            var buf: [8]u8 = undefined;
            const v = std.fmt.bufPrint(&buf, "s{d}", .{h - 1}) catch unreachable;
            try emit_field_write_dyn_len(t, f, v, op == .patch_field);
        },
        .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => |b| {
            const f: ir.Field = .{ .offset = b, .width = 1 };
            if (!t.em.field_valid(f) or !t.em.field_in_state(f)) return w.writeAll("  BAIL;\n");
            const val: []const u8 = if (op == .or_bit or op == .patch_bit_set) "1u" else "0u";
            const patch = op == .patch_bit_set or op == .patch_bit_clear;
            try emit_field_write_dyn_len(t, f, val, patch);
        },
        .patch_bit_set_dyn => try w.print(
            "  {{ u64 b_ = s{d}; if (b_ >= AOT_TB) BAIL;\n" ++
                "    if (wrx(os, oa, (u32)b_, 1u, ~0ull, 0, 0, 1u, 1)) BAIL; }}\n",
            .{h - 1},
        ),
        .mark_assigned => |s| try w.print("  lg |= 1ull << {d}u;\n", .{s}),
        .unchanged, .copy_unchanged, .write_zero_mask => try emit_mask_write(t, op),
        .bool_pop_grid => |r| try emit_pop_grid_op(t, r),
        else => unreachable,
    }
}

fn emit_mask_write(t: *Tape, op: GpuOp) Error!void {
    const w = t.em.w;
    assert(t.is_action());
    const m: WordVal = switch (op) {
        .unchanged => |mm| mm,
        .copy_unchanged => |c| c.mask,
        .write_zero_mask => |mm| mm,
        else => unreachable,
    };
    if (!t.em.mask_in_state(m)) return w.writeAll("  BAIL;\n");
    try w.print("  if (wmask(os, oa, {s}, ", .{if (op == .write_zero_mask) "AOT_ZERO" else "cur"});
    try t.em.word_lit(m);
    try w.writeAll(", 0)) BAIL;\n");
    if (op == .copy_unchanged) try w.print("  lg |= 0x{x}ull;\n", .{op.copy_unchanged.logical});
    assert(t.em.lanes <= m.len);
}

fn emit_pop_grid_op(t: *Tape, r: ir.Range) Error!void {
    const w = t.em.w;
    assert(t.is_action());
    const cells = t.em.slice_of(gpu_ir.GpuPopGridCell, t.em.prog.pop_grid_cells, r) orelse
        return w.writeAll("  BAIL;\n");
    for (cells) |cell| {
        const f: ir.Field = .{ .offset = cell.output_bit, .width = 1 };
        try w.writeAll("  { u32 a_ = 0;\n");
        try t.em.emit_pop_rule(cell.rule, "a_", "BAIL");
        if (!t.em.field_valid(f) or !t.em.field_in_state(f)) {
            try w.writeAll("  BAIL; }\n");
            continue;
        }
        try w.print("  if (wrf(os, oa, {d}u, 1u, ~0ull, 0, 0, a_, 0)) BAIL; }}\n", .{
            cell.output_bit,
        });
    }
    assert(cells.len == r.len);
}

// ====================================================================== C runtime text

const c_prelude =
    \\typedef __UINT64_TYPE__ u64;
    \\typedef __INT64_TYPE__ i64;
    \\typedef __UINT32_TYPE__ u32;
    \\typedef __INT32_TYPE__ i32;
    \\typedef __UINT8_TYPE__ u8;
    \\typedef __SIZE_TYPE__ usize;
    \\#define L AOT_LANES
    \\#define HID static inline __attribute__((always_inline))
    \\#define API __attribute__((visibility("default")))
    \\#define BAIL goto bail
    \\#define EMPTYK 0ull
    \\#define BUSYK 1ull
    \\#define TOPK (1ull << 63)
    \\#define ST_DONE 0
    \\#define ST_GROW 1
    \\#define ST_OUTFULL 2
    \\#define ST_STOPPED 3
    \\#define ST_VIOL 4
    \\#define ST_BAIL 5
    \\#define VK_INV 1u
    \\#define VK_DEADLOCK 2u
    \\#define VK_IMPLIED 6u
    \\#define ALL_INV (~0ull)
    \\#define ASINT(d, v) do { i64 t_ = (i64)(v); \
    \\  if (t_ < -2147483647LL - 1 || t_ > 2147483647LL) BAIL; (d) = (i32)t_; } while (0)
    \\#define ASBOOL(d, v) do { if ((u64)(v) > 1u) BAIL; (d) = (u32)(v); } while (0)
    \\#define INTV(x) ((u64)(i64)(x))
    \\
    \\/* Compiler-emitted block copies bind to these (no libc in the module). */
    \\__attribute__((visibility("hidden"))) void *memcpy(void *d, const void *s, usize n) {
    \\  volatile u8 *dp = (volatile u8 *)d; const volatile u8 *sp = (const volatile u8 *)s;
    \\  for (usize i = 0; i < n; i++) dp[i] = sp[i];
    \\  return d;
    \\}
    \\__attribute__((visibility("hidden"))) void *memmove(void *d, const void *s, usize n) {
    \\  volatile u8 *dp = (volatile u8 *)d; const volatile u8 *sp = (const volatile u8 *)s;
    \\  if (dp < sp) { for (usize i = 0; i < n; i++) dp[i] = sp[i]; }
    \\  else { for (usize i = n; i > 0; i--) dp[i - 1] = sp[i - 1]; }
    \\  return d;
    \\}
    \\__attribute__((visibility("hidden"))) void *memset(void *d, int c, usize n) {
    \\  volatile u8 *dp = (volatile u8 *)d;
    \\  for (usize i = 0; i < n; i++) dp[i] = (u8)c;
    \\  return d;
    \\}
    \\__attribute__((visibility("hidden"))) int memcmp(const void *a, const void *b, usize n) {
    \\  const volatile u8 *x = (const volatile u8 *)a;
    \\  const volatile u8 *y = (const volatile u8 *)b;
    \\  for (usize i = 0; i < n; i++) if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    \\  return 0;
    \\}
    \\
    \\typedef int (*AotHostEvalFn)(void *host_ctx, u32 wid, u32 rid,
    \\  const u64 *cur, u64 *os, u64 *oa, u64 *out_val);
    \\typedef struct AotShared {
    \\  u64 *tab; u64 tab_mask; u64 grow_at; u64 *reserved; u32 *stop;
    \\  const u64 *front; u64 front_len; u64 *cursor; u64 chunk;
    \\  void *host_ctx; AotHostEvalFn host_eval;
    \\  void *jit_ctx; u64 single_worker;
    \\} AotShared;
    \\typedef struct AotWorker {
    \\  AotShared *sh; u64 *out; u64 out_len; u64 out_cap;
    \\  u64 generated; u64 distinct; u64 expanded; u64 deg_sum; u64 budget;
    \\  u64 left_lo; u64 left_hi;
    \\  u32 status; u32 viol_kind; i32 viol_inv; u32 check_deadlock; u32 deg_max; u32 worker_id;
    \\  u64 viol_state[8];
    \\  u64 deg_hist[AOT_DEG_CAP];
    \\  u64 pad_end;
    \\} AotWorker;
    \\#define AOT_BATCH 32u
    \\typedef struct Pend { u64 st[L]; u64 h; u64 im; u32 aid; i32 ev; } Pend;
    \\typedef struct Ctx {
    \\  AotShared *sh; AotWorker *w; const u64 *cur; u32 emitted; u32 fresh; u32 np;
    \\  Pend pend[AOT_BATCH];
    \\} Ctx;
    \\
    \\static const u64 AOT_ZERO[L] = {0};
    \\static const u64 AOT_SMASK[L];
    \\#if defined(__x86_64__)
    \\#define CPU_RELAX() __builtin_ia32_pause()
    \\#elif defined(__aarch64__)
    \\#define CPU_RELAX() __asm__ __volatile__("yield")
    \\#else
    \\#define CPU_RELAX() ((void)0)
    \\#endif
    \\HID u64 mask64(u32 w) { return w >= 64u ? ~0ull : ((1ull << w) - 1ull); }
    \\HID u64 mix64(u64 v) {
    \\  u64 lo = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    \\  u64 hi = (lo ^ (lo >> 27)) * 0x94d049bb133111ebull;
    \\  return hi ^ (hi >> 31);
    \\}
    \\HID u64 hashk(const u64 *k) {
    \\  u64 h = 0x9e3779b97f4a7c15ull;
    \\  for (u32 i = 0; i < L; i++) h = mix64(h ^ k[i]);
    \\  return h;
    \\}
    \\HID u64 gf(const u64 *w, u32 off, u32 wd) {
    \\  if (wd == 0u) return 0;
    \\  u32 ln = off >> 6, sh = off & 63u;
    \\  u64 r = w[ln] >> sh;
    \\  if (sh + wd > 64u) r |= w[ln + 1u] << (64u - sh);
    \\  return r & mask64(wd);
    \\}
    \\HID void setf(u64 *w, u32 off, u32 wd, u64 raw) {
    \\  if (wd == 0u) return;
    \\  u32 ln = off >> 6, sh = off & 63u;
    \\  w[ln] = (w[ln] & ~(mask64(wd) << sh)) | (raw << sh);
    \\  if (sh + wd > 64u) { u32 rem = 64u - sh; u64 hm = mask64(wd - rem);
    \\    w[ln + 1u] = (w[ln + 1u] & ~hm) | (raw >> rem); }
    \\}
    \\HID void fmask(u64 *m, u32 off, u32 wd, u64 raw) {
    \\  for (u32 i = 0; i < L; i++) m[i] = 0;
    \\  if (wd == 0u) return;
    \\  u32 ln = off >> 6, sh = off & 63u;
    \\  m[ln] = raw << sh;
    \\  if (sh + wd > 64u) m[ln + 1u] = raw >> (64u - sh);
    \\}
    \\HID int fok(u32 off, u32 wd) {
    \\  return off <= 65535u && wd <= 64u && off <= AOT_TB && wd <= AOT_TB - off;
    \\}
    \\HID int wmask(u64 *os, u64 *oa, const u64 *v, const u64 *m, int patch) {
    \\  for (u32 i = 0; i < L; i++) {
    \\    u64 ov = oa[i] & m[i];
    \\    if (patch) { if (ov != m[i]) return 1; }
    \\    else if ((ov & v[i]) != (ov & os[i])) return 1;
    \\  }
    \\  for (u32 i = 0; i < L; i++) { os[i] = (os[i] & ~m[i]) | (v[i] & m[i]); oa[i] |= m[i]; }
    \\  return 0;
    \\}
    \\HID int wfld(u64 *os, u64 *oa, u32 off, u32 wd, u64 raw, int patch) {
    \\  u64 m[L], v[L];
    \\  fmask(m, off, wd, mask64(wd)); fmask(v, off, wd, raw);
    \\  return wmask(os, oa, v, m, patch);
    \\}
    \\HID int smok(u32 off, u32 wd) {
    \\  u64 m[L]; fmask(m, off, wd, mask64(wd));
    \\  for (u32 i = 0; i < L; i++) if ((m[i] & ~AOT_SMASK[i]) != 0u) return 0;
    \\  return 1;
    \\}
    \\HID int nxok(const u64 *oa, u32 off, u32 wd) {
    \\  u64 m[L]; fmask(m, off, wd, mask64(wd));
    \\  for (u32 i = 0; i < L; i++) if ((oa[i] & m[i]) != m[i]) return 0;
    \\  return 1;
    \\}
    \\HID int dec(u64 raw, u64 maxc, int hb, i32 base, u64 *out) {
    \\  if (raw > maxc) return 1;
    \\  if (!hb) { *out = raw; return 0; }
    \\  if (raw > 0xffffffffull) return 1;
    \\  i64 x = (i64)base + (i64)raw;
    \\  if (x > 2147483647LL) return 1;
    \\  *out = INTV(x); return 0;
    \\}
    \\HID int enc(u64 v, u64 maxc, u32 wd, int hb, i32 base, u64 *raw) {
    \\  u64 r = v;
    \\  if (hb) { i64 t = (i64)v; if (t < -2147483647LL - 1 || t > 2147483647LL) return 1;
    \\    i64 d = t - (i64)base; if (d < 0) return 1; r = (u64)d; }
    \\  if (r > maxc || r > mask64(wd)) return 1;
    \\  *raw = r; return 0;
    \\}
    \\HID int rdf(const u64 *src, u32 off, u32 wd, u64 maxc, int hb, i32 base, u64 *out) {
    \\  return dec(gf(src, off, wd), maxc, hb, base, out);
    \\}
    \\HID int wrf(u64 *os, u64 *oa, u32 off, u32 wd, u64 maxc, int hb, i32 base, u64 v, int patch) {
    \\  u64 raw; if (enc(v, maxc, wd, hb, base, &raw)) return 1;
    \\  return wfld(os, oa, off, wd, raw, patch);
    \\}
    \\HID int rdx(const u64 *src, const u64 *oa, u32 off, u32 wd, u64 maxc, int hb, i32 base,
    \\    u64 *out) {
    \\  if (!fok(off, wd)) return 1;
    \\  if (oa && !nxok(oa, off, wd)) return 1;
    \\  return rdf(src, off, wd, maxc, hb, base, out);
    \\}
    \\HID int wrx(u64 *os, u64 *oa, u32 off, u32 wd, u64 maxc, int hb, i32 base, u64 v, int patch) {
    \\  if (!fok(off, wd) || !smok(off, wd)) return 1;
    \\  return wrf(os, oa, off, wd, maxc, hb, base, v, patch);
    \\}
    \\HID int wzx(u64 *os, u64 *oa, u32 off, u32 wd, int patch) {
    \\  if (!fok(off, wd) || !smok(off, wd)) return 1;
    \\  u64 m[L]; fmask(m, off, wd, mask64(wd));
    \\  return wmask(os, oa, AOT_ZERO, m, patch);
    \\}
    \\HID u32 popc_and(const u64 *a, const u64 *m) {
    \\  u32 c = 0; for (u32 i = 0; i < L; i++) c += (u32)__builtin_popcountll(a[i] & m[i]);
    \\  return c;
    \\}
    \\HID int mtest(const u64 *s, const u64 *m, const u64 *v) {
    \\  for (u32 i = 0; i < L; i++) if ((s[i] & m[i]) != v[i]) return 0;
    \\  return 1;
    \\}
    \\HID int anyand(const u64 *s, const u64 *m) {
    \\  for (u32 i = 0; i < L; i++) if ((s[i] & m[i]) != 0u) return 1;
    \\  return 0;
    \\}
    \\HID int allm(const u64 *s, const u64 *m) { return mtest(s, m, m); }
    \\HID int nonem(const u64 *s, const u64 *m) { return !anyand(s, m); }
    \\HID int eqw(const u64 *a, const u64 *b) {
    \\  for (u32 i = 0; i < L; i++) if (a[i] != b[i]) return 0;
    \\  return 1;
    \\}
    \\HID int nzw(const u64 *a) {
    \\  for (u32 i = 0; i < L; i++) if (a[i] != 0u) return 1;
    \\  return 0;
    \\}
    \\HID u64 smb(i32 v, i32 base) {
    \\  i64 b = (i64)v - (i64)base;
    \\  if (b < 0 || b >= 64) return 0;
    \\  return 1ull << (u32)b;
    \\}
    \\HID int sq_tail(u64 *nx, const u64 *sw, u32 slo, u32 slw, u32 sfo, u32 sfw, u32 sst, u32 scap,
    \\    u32 dlo, u32 dlw, u32 dfo, u32 dfw, u32 dst, u32 dcap) {
    \\  u64 len = gf(sw, slo, slw); (void)scap;
    \\  if (len > scap || len == 0u) return 1;
    \\  u64 nl = len - 1u;
    \\  if (nl > mask64(dlw) || dlo + dlw > AOT_KB) return 1;
    \\  setf(nx, dlo, dlw, nl);
    \\  for (u32 i = 0; i < dcap; i++) {
    \\    u64 doff = (u64)dfo + (u64)i * dst, raw = 0;
    \\    if (doff > 65535u || doff + dfw > AOT_KB) return 1;
    \\    if ((u64)i < nl) { u64 so = (u64)sfo + (u64)(i + 1u) * sst;
    \\      if (so > 65535u || so + sfw > AOT_KB) return 1; raw = gf(sw, (u32)so, sfw); }
    \\    if (raw > mask64(dfw)) return 1;
    \\    setf(nx, (u32)doff, dfw, raw);
    \\  }
    \\  return 0;
    \\}
    \\HID int sq_app(u64 *nx, const u64 *sw, u64 er, u32 slo, u32 slw, u32 sfo, u32 sfw, u32 sst,
    \\    u32 scap, u32 dlo, u32 dlw, u32 dfo, u32 dfw, u32 dst, u32 dcap) {
    \\  u64 len = gf(sw, slo, slw);
    \\  if (len > scap) return 1;
    \\  u64 nl = len + 1u;
    \\  if (nl > dcap || nl > mask64(dlw) || dlo + dlw > AOT_KB) return 1;
    \\  setf(nx, dlo, dlw, nl);
    \\  for (u32 i = 0; i < dcap; i++) {
    \\    u64 doff = (u64)dfo + (u64)i * dst, raw = 0;
    \\    if (doff > 65535u || doff + dfw > AOT_KB) return 1;
    \\    if ((u64)i < len) { u64 so = (u64)sfo + (u64)i * sst;
    \\      if (so > 65535u || so + sfw > AOT_KB) return 1; raw = gf(sw, (u32)so, sfw); }
    \\    else if ((u64)i == len) raw = er;
    \\    if (raw > mask64(dfw)) return 1;
    \\    setf(nx, (u32)doff, dfw, raw);
    \\  }
    \\  return 0;
    \\}
    \\
    \\/* Concurrent visited set: L lanes per slot; the last lane is the claim word. A valid
    \\ * state never sets the top bit of its last lane, so the claim word stores that lane with
    \\ * the top bit set: zero-filled memory is an empty table and 1 marks a slot being written. */
    \\HID int tab_insert_h(AotShared *sh, const u64 *k, u64 h) {
    \\  u64 mask = sh->tab_mask, slot = h & mask;
    \\  for (u64 p = 0; p <= mask; p++) {
    \\    u64 *e = sh->tab + slot * L;
    \\    u64 ctl = __atomic_load_n(&e[L - 1u], __ATOMIC_ACQUIRE);
    \\    u64 tag = k[L - 1u] | TOPK;
    \\    if (ctl == EMPTYK) {
    \\      u64 exp = EMPTYK;
    \\      if (L == 1u) {
    \\        if (__atomic_compare_exchange_n(&e[0], &exp, tag, 0, __ATOMIC_ACQ_REL,
    \\                                        __ATOMIC_ACQUIRE))
    \\          return 1;
    \\      } else if (__atomic_compare_exchange_n(&e[L - 1u], &exp, BUSYK, 0, __ATOMIC_ACQ_REL,
    \\                 __ATOMIC_ACQUIRE)) {
    \\        for (u32 i = 0; i + 1u < L; i++) __atomic_store_n(&e[i], k[i], __ATOMIC_RELAXED);
    \\        __atomic_store_n(&e[L - 1u], tag, __ATOMIC_RELEASE);
    \\        return 1;
    \\      }
    \\      ctl = exp;
    \\    }
    \\    while (L > 1u && ctl == BUSYK) {
    \\      CPU_RELAX();
    \\      ctl = __atomic_load_n(&e[L - 1u], __ATOMIC_ACQUIRE);
    \\    }
    \\    if (ctl == tag) {
    \\      int eq = 1;
    \\      for (u32 i = 0; i + 1u < L; i++)
    \\        if (__atomic_load_n(&e[i], __ATOMIC_RELAXED) != k[i]) { eq = 0; break; }
    \\      if (eq) return 0;
    \\    }
    \\    slot = (slot + 1u) & mask;
    \\  }
    \\  return -1;
    \\}
    \\HID int tab_insert(AotShared *sh, const u64 *k) { return tab_insert_h(sh, k, hashk(k)); }
    \\static int viol(Ctx *c, u32 kind, i32 inv, const u64 *st) {
    \\  AotWorker *w = c->w;
    \\  w->viol_kind = kind; w->viol_inv = inv;
    \\  for (u32 i = 0; i < L; i++) w->viol_state[i] = st[i];
    \\  __atomic_store_n(c->sh->stop, 2u, __ATOMIC_RELAXED);
    \\  return ST_VIOL;
    \\}
    \\HID void push_out(AotWorker *w, const u64 *st) {
    \\  u64 *d = w->out + w->out_len * L;
    \\  for (u32 i = 0; i < L; i++) d[i] = st[i];
    \\  w->out_len++;
    \\}
    \\
;

const c_candidates =
    \\static int chk_domain(AotShared *sh, u32 wid, const u64 *s, u32 *ok);
    \\static int chk_cons(AotShared *sh, u32 wid, const u64 *s, u32 *ok);
    \\static int chk_impl(AotShared *sh, u32 wid, const u64 *cur, const u64 *nx, u32 *ok);
    \\static int chk_impl_init(AotShared *sh, u32 wid, const u64 *s, u32 *ok);
    \\static int chk_invs(AotShared *sh, u32 wid, const u64 *s, u32 aid, u64 im,
    \\    i32 ev, int is_init, i32 *vi);
    \\/* Second half of `handle_candidate`: visited-set insert (slot prefetched at emit time),
    \\ * fresh count, invariants, frontier append. */
    \\static int flush(Ctx *c) {
    \\  AotWorker *w = c->w; AotShared *sh = c->sh; u32 wid = w->worker_id; i32 vi = -1;
    \\  for (u32 i = 0; i < c->np; i++) {
    \\    Pend *p = &c->pend[i];
    \\    int r = tab_insert_h(sh, p->st, p->h);
    \\    if (r < 0) return ST_BAIL;
    \\    if (r == 0) continue;
    \\    w->distinct++; c->fresh++;
    \\    if (c->fresh > AOT_MAX_FRESH || w->budget == 0u) return ST_BAIL;
    \\    w->budget--;
    \\    if (chk_invs(sh, wid, p->st, p->aid, p->im, p->ev, 0, &vi)) return ST_BAIL;
    \\    if (vi >= 0) return viol(c, VK_INV, vi, p->st);
    \\    push_out(w, p->st);
    \\  }
    \\  c->np = 0;
    \\  return 0;
    \\}
    \\/* `handle_candidate` for a successor of `c->cur` (gpu_sim order of checks); the insert
    \\ * is batched so the table probes of one expansion overlap in memory. */
    \\static int cand(Ctx *c, const u64 *nx, u32 aid, u64 im, i32 ev, u64 mult) {
    \\  AotWorker *w = c->w; AotShared *sh = c->sh; u32 wid = w->worker_id;
    \\  u32 ok = 0, allowed = 0; i32 vi = -1;
    \\  if (mult == 0u) return 0;
    \\  w->generated += mult; c->emitted += (u32)(mult > 0xffffffffu ? 0xffffffffu : mult);
    \\  if (nx[L - 1u] & TOPK) return ST_BAIL;
    \\  if (chk_domain(sh, wid, nx, &ok) || !ok) return ST_BAIL;
    \\  if (chk_cons(sh, wid, nx, &allowed)) return ST_BAIL;
    \\  if (chk_impl(sh, wid, c->cur, nx, &ok)) return ST_BAIL;
    \\  if (!ok) return viol(c, VK_IMPLIED, -1, nx);
    \\  if (!allowed) {
    \\    if (chk_invs(sh, wid, nx, aid, im, ev, 0, &vi)) return ST_BAIL;
    \\    if (vi >= 0) return viol(c, VK_INV, vi, nx);
    \\    return 0;
    \\  }
    \\  Pend *p = &c->pend[c->np++];
    \\  for (u32 i = 0; i < L; i++) p->st[i] = nx[i];
    \\  p->h = hashk(nx); p->im = im; p->aid = aid; p->ev = ev;
    \\  __builtin_prefetch(sh->tab + (p->h & sh->tab_mask) * L, 1, 1);
    \\  if (c->np == AOT_BATCH) return flush(c);
    \\  return 0;
    \\}
    \\/* `handle_candidate(is_init = true)`. */
    \\static int cand_init(Ctx *c, const u64 *st) {
    \\  AotWorker *w = c->w; AotShared *sh = c->sh; u32 wid = w->worker_id;
    \\  u32 ok = 0, allowed = 0; i32 vi = -1;
    \\  w->generated++;
    \\  if (st[L - 1u] & TOPK) return ST_BAIL;
    \\  if (chk_domain(sh, wid, st, &ok) || !ok) return ST_BAIL;
    \\  if (chk_cons(sh, wid, st, &allowed)) return ST_BAIL;
    \\  if (!allowed) {
    \\    if (chk_invs(sh, wid, st, 0xffffffffu, ALL_INV, -1, 1, &vi)) return ST_BAIL;
    \\    if (vi >= 0) return viol(c, VK_INV, vi, st);
    \\    return 0;
    \\  }
    \\  if (chk_impl_init(sh, wid, st, &ok)) return ST_BAIL;
    \\  if (!ok) return viol(c, VK_IMPLIED, -1, st);
    \\  int r = tab_insert(sh, st);
    \\  if (r < 0) return ST_BAIL;
    \\  if (r == 0) return 0;
    \\  w->distinct++;
    \\  if (w->out_len >= w->out_cap) return ST_BAIL;
    \\  if (chk_invs(sh, wid, st, 0xffffffffu, ALL_INV, -1, 1, &vi)) return ST_BAIL;
    \\  if (vi >= 0) return viol(c, VK_INV, vi, st);
    \\  push_out(w, st);
    \\  return 0;
    \\}
    \\
;

const c_epilogue =
    \\HID int prep(AotShared *sh, AotWorker *w) {
    \\  if (__atomic_load_n(sh->stop, __ATOMIC_RELAXED)) return ST_STOPPED;
    \\  if (w->out_cap - w->out_len < AOT_MAX_FRESH) return ST_OUTFULL;
    \\  if (w->budget < AOT_MAX_FRESH) {
    \\    u64 old = __atomic_fetch_add(sh->reserved, (u64)AOT_BLOCK, __ATOMIC_RELAXED);
    \\    if (old + AOT_BLOCK > sh->grow_at) {
    \\      u32 z = 0;
    \\      __atomic_compare_exchange_n(sh->stop, &z, 1u, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    \\      return ST_GROW;
    \\    }
    \\    w->budget += AOT_BLOCK;
    \\  }
    \\  return 0;
    \\}
    \\API int ttla_aot_work(AotShared *sh, AotWorker *w) {
    \\  for (;;) {
    \\    u64 lo = __atomic_fetch_add(sh->cursor, sh->chunk, __ATOMIC_RELAXED);
    \\    if (lo >= sh->front_len) { w->status = ST_DONE; return ST_DONE; }
    \\    u64 hi = lo + sh->chunk;
    \\    if (hi > sh->front_len) hi = sh->front_len;
    \\    for (u64 i = lo; i < hi; i++) {
    \\      int p = prep(sh, w);
    \\      if (p) { w->left_lo = i; w->left_hi = hi; w->status = (u32)p; return p; }
    \\      Ctx c; c.sh = sh; c.w = w; c.cur = sh->front + i * L; c.emitted = 0; c.fresh = 0;
    \\      c.np = 0;
    \\      int r = expand_one(&c);
    \\      if (r) {
    \\        __atomic_store_n(sh->stop, 2u, __ATOMIC_RELAXED);
    \\        if (r == ST_BAIL) for (u32 j = 0; j < L; j++) w->viol_state[j] = c.cur[j];
    \\        w->status = (u32)r; return r;
    \\      }
    \\    }
    \\  }
    \\}
    \\API int ttla_aot_seed(AotShared *sh, AotWorker *w, const u64 *states, u64 n) {
    \\  for (u64 i = 0; i < n; i++) {
    \\    Ctx c; c.sh = sh; c.w = w; c.cur = states + i * L; c.emitted = 0; c.fresh = 0;
    \\    c.np = 0;
    \\    int r = cand_init(&c, states + i * L);
    \\    if (r) { w->status = (u32)r; return r; }
    \\  }
    \\  w->status = ST_DONE;
    \\  return 0;
    \\}
    \\API int ttla_aot_rehash(AotShared *sh, const u64 *old, u64 lo, u64 hi) {
    \\  for (u64 i = lo; i < hi; i++) {
    \\    const u64 *e = old + i * L;
    \\    if (e[L - 1u] == EMPTYK) continue;
    \\    u64 k[L];
    \\    for (u32 j = 0; j < L; j++) k[j] = e[j];
    \\    k[L - 1u] &= ~TOPK;
    \\    if (tab_insert(sh, k) != 1) return ST_BAIL;
    \\  }
    \\  return 0;
    \\}
    \\API u32 ttla_aot_abi(void) { return AOT_ABI; }
    \\API void ttla_aot_layout(u64 *o) {
    \\  o[0] = sizeof(AotShared); o[1] = sizeof(AotWorker);
    \\  o[2] = __builtin_offsetof(AotWorker, status);
    \\  o[3] = __builtin_offsetof(AotWorker, viol_state);
    \\  o[4] = __builtin_offsetof(AotWorker, deg_hist); o[5] = AOT_LANES;
    \\  o[6] = AOT_MAX_FRESH; o[7] = AOT_DEG_CAP;
    \\}
    \\
;
