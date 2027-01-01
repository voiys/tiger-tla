//! Guard-field lookup tables, inline single-field body checks, and guarded-implication
//! body extraction for `gpu_jit_inv_plan.zig`.
//!
//! Keeps `gpu_jit_inv_plan.zig` under 1000 lines and zero-dependency on codegen backends.
//! Every optimization is strictly semantics-preserving on error-free pure invariant tapes.

const std = @import("std");
const assert = std.debug.assert;
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const rt_fields = @import("gpu_jit_rt_fields.zig");

const GpuOp = gpu_ir.GpuOp;
const GpuProgram = gpu_ir.GpuProgram;
const WordVal = gpu_ir.WordVal;

pub const max_conj: usize = 64;
pub const max_tape_ops: usize = 4096;
pub const max_guard_fields: usize = 4;
pub const gf_max_width: u8 = 5;
pub const gf_table_len: usize = 32;

/// Single-field inline predicate used for BOTH leading implication guards and trivial bodies:
/// - `kind == 0`: always true (unused / handled by `GuardField` or compiled `PredFn`).
/// - `kind == 1`: field bitmask (`width <= 6`, `(imm >> v) & 1 != 0`).
/// - `kind == 2`: field equality (`v == imm`).
/// - `kind == 3`: field inequality (`v != imm`).
pub const InlineGuard = struct {
    kind: u8 = 0,
    width: u8 = 0,
    off: u16 = 0,
    imm: u64 = 0,

    pub inline fn holds_val(self: InlineGuard, v: u64) bool {
        comptime assert(@sizeOf(InlineGuard) == 16);
        assert(self.kind <= 3);
        return switch (self.kind) {
            0 => true,
            1 => v < 64 and ((self.imm >> @intCast(v)) & 1) != 0,
            2 => v == self.imm,
            3 => v != self.imm,
            else => true,
        };
    }

    pub inline fn holds(self: InlineGuard, comptime L: usize, st: [*]const u64) bool {
        comptime assert(L == 1 or L == 2 or L == 4 or L == 8);
        comptime assert(@sizeOf(InlineGuard) == 16);
        if (self.kind == 0) return true;
        return self.holds_val(read_bits_lanes(L, st, self.off, self.width));
    }

    pub fn read_mask(self: InlineGuard) WordVal {
        assert(self.kind <= 3);
        assert(@as(u32, self.off) + self.width <= 512);
        var mask = gpu_ir.word_zero;
        if (self.kind != 0 and self.width > 0) {
            rt_fields.set_mask_bits(&mask, self.off, self.width);
        }
        return mask;
    }

    /// Converts narrow equality/inequality (`width <= 6`) into canonical `kind == 1` bitmask
    /// so `check_invs_plan_mask` evaluates inline bodies branchlessly without switching on `kind`.
    pub fn canonicalize(self: InlineGuard) InlineGuard {
        assert(self.kind <= 3);
        assert(self.width <= 64);
        if (self.width == 0 or self.width > 6) return self;
        if (self.kind == 2 and self.imm < 64) {
            return .{
                .kind = 1,
                .width = self.width,
                .off = self.off,
                .imm = @as(u64, 1) << @intCast(self.imm),
            };
        }
        if (self.kind == 3 and self.imm < 64) {
            return .{
                .kind = 1,
                .width = self.width,
                .off = self.off,
                .imm = ~(@as(u64, 1) << @intCast(self.imm)),
            };
        }
        return self;
    }
};

/// Branchless active-conjunct lookup table keyed by a single small state field (`width <= 5`).
pub const GuardField = struct {
    off: u16 = 0,
    width: u8 = 0,
    shift_u6: u6 = 0,
    wmask: u64 = 0,
    active: [gf_table_len]u64 = @splat(0),
};

pub inline fn read_bits_lanes(comptime L: usize, st: [*]const u64, off: u16, width: u8) u64 {
    comptime assert(L == 1 or L == 2 or L == 4 or L == 8);
    comptime assert(@sizeOf(u64) == 8);
    const wmask: u64 = if (width >= 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(width)) - 1;
    if (comptime L == 1) {
        return (st[0] >> @as(u6, @truncate(off))) & wmask;
    }
    const lane: usize = off >> 6;
    const bit: u6 = @truncate(off);
    var v = st[lane] >> bit;
    if (@as(u32, bit) + width > 64) {
        v |= st[lane + 1] << @as(u6, @intCast(64 - @as(u32, bit)));
    }
    return v & wmask;
}

pub const GuardMatch = struct {
    guard: InlineGuard = .{},
    next_pc: usize = 0,
};

pub fn is_conj_tail(ops: []const GpuOp) bool {
    assert(ops.len <= max_tape_ops + 4);
    if (ops.len < 5) return false;
    const n = ops.len;
    assert(n >= 5);
    return ops[n - 3] == .push and ops[n - 3].push == 1 and
        ops[n - 2] == .jump and ops[n - 2].jump == n and
        ops[n - 1] == .push and ops[n - 1].push == 0;
}

pub fn is_pass_target(ops: []const GpuOp, start_tgt: u32) bool {
    assert(ops.len <= max_tape_ops + 4);
    const n = ops.len;
    if (n < 2) return false;
    // Standalone implication tail `[jump(n), push 1]` has pass target `n - 1`.
    const imp_pass: ?usize = if (ops[n - 2] == .jump and ops[n - 2].jump == n and
        ops[n - 1] == .push and ops[n - 1].push == 1)
        n - 1
    else
        null;
    const conj_pass: ?usize = if (is_conj_tail(ops)) n - 3 else null;
    if (imp_pass == null and conj_pass == null) return false;
    var pc: usize = start_tgt;
    var steps: usize = 0;
    while (steps < 6) : (steps += 1) {
        if (conj_pass != null and pc == conj_pass.?) return true;
        if (imp_pass != null and pc == imp_pass.?) return true;
        if (pc >= n) return false;
        if (ops[pc] == .jump) {
            pc = ops[pc].jump;
            continue;
        }
        if (pc + 1 < n and ops[pc] == .push) {
            const val = ops[pc].push;
            if (val == 1 and ops[pc + 1] == .jump_if_false) {
                pc += 2;
                continue;
            }
            if (val == 0 and ops[pc + 1] == .jump_if_true) {
                pc += 2;
                continue;
            }
            if (val == 1 and ops[pc + 1] == .jump_if_true) {
                pc = ops[pc + 1].jump_if_true;
                continue;
            }
            if (val == 0 and ops[pc + 1] == .jump_if_false) {
                pc = ops[pc + 1].jump_if_false;
                continue;
            }
        }
        return false;
    }
    return false;
}

pub fn field_code_of(f: ir.Field, c: u64) ?u64 {
    assert(f.width > 0);
    assert(f.width <= 64);
    const full = ir.mask64(f.width);
    if (f.int_base) |base| {
        const iv = ir.as_int(c) catch |err| switch (err) {
            error.Bail => return null,
        };
        const dist = @as(i64, iv) - @as(i64, base);
        if (dist < 0 or dist > full) return null;
        return @intCast(dist);
    }
    return if (c <= full) c else null;
}

pub fn extract_field_set_guard(prog: *const GpuProgram, f: ir.Field, op1: GpuOp) InlineGuard {
    assert(f.width > 0);
    assert(f.width <= 64);
    if (f.width > 6 or f.max_code >= 64) return .{};
    const lim: usize = @intCast(@min(f.max_code, ir.mask64(f.width)));
    var mask: u64 = 0;
    switch (op1) {
        .int_in_slice => |rg| {
            if (rg.start > prog.values.len or rg.len > prog.values.len - rg.start) {
                return .{};
            }
            for (prog.values[rg.start..][0..rg.len]) |v| {
                const code = field_code_of(f, v) orelse continue;
                if (code < 64) mask |= @as(u64, 1) << @intCast(code);
            }
        },
        .int_in_bit_mask => |im| {
            const base = f.int_base orelse return .{};
            for (0..lim + 1) |raw| {
                const iv: i64 = @as(i64, base) + @as(i64, @intCast(raw));
                const d = iv - @as(i64, im.base);
                if (d >= 0 and d < 64 and ((im.mask >> @intCast(d)) & 1) != 0) {
                    mask |= @as(u64, 1) << @intCast(raw);
                }
            }
        },
        .int_in_range => |irng| {
            const base = f.int_base orelse return .{};
            for (0..lim + 1) |raw| {
                const iv: i64 = @as(i64, base) + @as(i64, @intCast(raw));
                if (iv >= irng.lo and iv <= irng.hi) {
                    mask |= @as(u64, 1) << @intCast(raw);
                }
            }
        },
        else => return .{},
    }
    return .{ .kind = 1, .width = f.width, .off = f.offset, .imm = mask };
}

fn extract_field_cmp_mask(f: ir.Field, c: u64, cmp: ir.IntCmp) InlineGuard {
    assert(f.width > 0);
    assert(f.width <= 64);
    if (f.width > 6 or f.max_code >= 64) return .{};
    const base = f.int_base orelse return .{};
    const rhs = ir.as_int(c) catch |err| switch (err) {
        error.Bail => return .{},
    };
    const lim: usize = @intCast(@min(f.max_code, ir.mask64(f.width)));
    var mask: u64 = 0;
    for (0..lim + 1) |raw| {
        const lhs: i64 = @as(i64, base) + @as(i64, @intCast(raw));
        const ok = switch (cmp) {
            .eq => lhs == rhs,
            .ne => lhs != rhs,
            .lt => lhs < rhs,
            .le => lhs <= rhs,
            .gt => lhs > rhs,
            .ge => lhs >= rhs,
        };
        if (ok) mask |= @as(u64, 1) << @intCast(raw);
    }
    return .{ .kind = 1, .width = f.width, .off = f.offset, .imm = mask };
}

fn parse_bit_guard_at(prog: *const GpuProgram, ops: []const GpuOp, pc: usize) GuardMatch {
    assert(pc < ops.len);
    assert(ops[pc] == .read_bit);
    const b = ops[pc].read_bit;
    if (b >= prog.total_bits or pc + 1 >= ops.len) return .{};
    if (ops[pc + 1] == .jump_if_false and is_pass_target(ops, ops[pc + 1].jump_if_false)) {
        return .{ .guard = .{ .kind = 2, .width = 1, .off = b, .imm = 1 }, .next_pc = pc + 2 };
    }
    if (ops[pc + 1] == .jump_if_true and is_pass_target(ops, ops[pc + 1].jump_if_true)) {
        return .{ .guard = .{ .kind = 2, .width = 1, .off = b, .imm = 0 }, .next_pc = pc + 2 };
    }
    if (pc + 2 < ops.len and ops[pc + 1] == .bool_not and
        ops[pc + 2] == .jump_if_false and is_pass_target(ops, ops[pc + 2].jump_if_false))
    {
        return .{ .guard = .{ .kind = 2, .width = 1, .off = b, .imm = 0 }, .next_pc = pc + 3 };
    }
    return .{};
}

/// Parses a single-field short-circuit guard starting at `pc` whose branch skips to a pass tail.
pub fn parse_guard_at(prog: *const GpuProgram, ops: []const GpuOp, pc: usize) GuardMatch {
    assert(prog.total_bits <= 512);
    if (pc + 2 >= ops.len or ops.len > max_tape_ops + 4) return .{};
    assert(pc < ops.len);
    if (ops[pc] == .read_bit) return parse_bit_guard_at(prog, ops, pc);
    if (ops[pc] != .read_field) return .{};
    const rf = ops[pc].read_field;
    const f = rf.field;
    if (rf.source != .current or f.width == 0 or f.width > 64) return .{};
    if (@as(u32, f.offset) + f.width > prog.total_bits) return .{};
    if (f.width == 1 and f.int_base == null and f.max_code <= 1) {
        if (ops[pc + 1] == .jump_if_false and is_pass_target(ops, ops[pc + 1].jump_if_false)) {
            return .{
                .guard = .{ .kind = 2, .width = 1, .off = f.offset, .imm = 1 },
                .next_pc = pc + 2,
            };
        }
        if (ops[pc + 1] == .bool_not and pc + 2 < ops.len and
            ops[pc + 2] == .jump_if_false and is_pass_target(ops, ops[pc + 2].jump_if_false))
        {
            return .{
                .guard = .{ .kind = 2, .width = 1, .off = f.offset, .imm = 0 },
                .next_pc = pc + 3,
            };
        }
    }
    if (pc + 2 < ops.len and ops[pc + 2] == .jump_if_false and
        is_pass_target(ops, ops[pc + 2].jump_if_false))
    {
        const sg = extract_field_set_guard(prog, f, ops[pc + 1]);
        if (sg.kind != 0) return .{ .guard = sg, .next_pc = pc + 3 };
    }
    if (pc + 3 < ops.len and ops[pc + 1] == .push and ops[pc + 2] == .eq) {
        const code = field_code_of(f, ops[pc + 1].push) orelse return .{};
        if (ops[pc + 3] == .jump_if_false and is_pass_target(ops, ops[pc + 3].jump_if_false)) {
            return .{
                .guard = .{ .kind = 2, .width = f.width, .off = f.offset, .imm = code },
                .next_pc = pc + 4,
            };
        }
        if (ops[pc + 3] == .jump_if_true and is_pass_target(ops, ops[pc + 3].jump_if_true)) {
            return .{
                .guard = .{ .kind = 3, .width = f.width, .off = f.offset, .imm = code },
                .next_pc = pc + 4,
            };
        }
        if (pc + 4 < ops.len and ops[pc + 3] == .bool_not and
            ops[pc + 4] == .jump_if_false and is_pass_target(ops, ops[pc + 4].jump_if_false))
        {
            return .{
                .guard = .{ .kind = 3, .width = f.width, .off = f.offset, .imm = code },
                .next_pc = pc + 5,
            };
        }
    }
    return .{};
}

/// Returns the `[body_start .. body_end)` slice of a guarded or unguarded invariant tape,
/// or `null` if the tail does not match a recognized implication/conjunction wrapper.
pub fn extract_body_slice(
    ops: []const GpuOp,
    body_start: usize,
    guarded: bool,
) ?[]const GpuOp {
    assert(body_start <= ops.len);
    assert(ops.len <= max_tape_ops + 4);
    const n = ops.len;
    if (guarded) {
        if (n >= body_start + 7 and is_conj_tail(ops) and
            ops[n - 6] == .jump and ops[n - 6].jump == n - 4 and
            ops[n - 5] == .push and ops[n - 5].push == 1 and
            ops[n - 4] == .jump_if_false and ops[n - 4].jump_if_false == n - 1)
        {
            return ops[body_start .. n - 6];
        }
        if (n >= body_start + 3 and
            ops[n - 2] == .jump and ops[n - 2].jump == n and
            ops[n - 1] == .push and ops[n - 1].push == 1)
        {
            return ops[body_start .. n - 2];
        }
        return null;
    }
    if (n >= 5 and is_conj_tail(ops) and
        ops[n - 4] == .jump_if_false and ops[n - 4].jump_if_false == n - 1)
    {
        return ops[0 .. n - 4];
    }
    return ops;
}

/// Matches straight-line single-field predicate bodies (`field == imm`, `field != imm`,
/// `flag`, `~flag`, `bit`, `~bit`, `field \in S`, `field <cmp> imm`).
pub fn match_inline_body(prog: *const GpuProgram, body: []const GpuOp) InlineGuard {
    assert(prog.total_bits <= 512);
    if (body.len == 0 or body.len > 4) return .{};
    assert(body.len <= 4);
    if (body[0] == .read_bit) {
        const b = body[0].read_bit;
        if (b >= prog.total_bits) return .{};
        if (body.len == 1) return .{ .kind = 2, .width = 1, .off = b, .imm = 1 };
        if (body.len == 2 and body[1] == .bool_not) {
            return .{ .kind = 2, .width = 1, .off = b, .imm = 0 };
        }
        return .{};
    }
    if (body[0] != .read_field) return .{};
    const rf = body[0].read_field;
    const f = rf.field;
    if (rf.source != .current or f.width == 0 or f.width > 64) return .{};
    if (@as(u32, f.offset) + f.width > prog.total_bits) return .{};
    if (body.len == 1 and f.width == 1 and f.int_base == null and f.max_code <= 1) {
        return .{ .kind = 2, .width = 1, .off = f.offset, .imm = 1 };
    }
    if (body.len == 2 and body[1] == .bool_not and
        f.width == 1 and f.int_base == null and f.max_code <= 1)
    {
        return .{ .kind = 2, .width = 1, .off = f.offset, .imm = 0 };
    }
    if (body.len == 2) return extract_field_set_guard(prog, f, body[1]);
    if (body.len == 3 and body[1] == .push and body[2] == .eq) {
        const code = field_code_of(f, body[1].push) orelse return .{};
        return .{ .kind = 2, .width = f.width, .off = f.offset, .imm = code };
    }
    if (body.len == 4 and body[1] == .push and body[2] == .eq and body[3] == .bool_not) {
        const code = field_code_of(f, body[1].push) orelse return .{};
        return .{ .kind = 3, .width = f.width, .off = f.offset, .imm = code };
    }
    if (body.len == 3 and body[1] == .push and body[2] == .int_cmp) {
        return extract_field_cmp_mask(f, body[1].push, body[2].int_cmp);
    }
    return .{};
}

pub fn mask_to_pred(lanes: u8, m: gpu_ir.GpuMaskTest, invert: bool) InlineGuard {
    assert(lanes >= 1);
    assert(lanes <= 8);
    const ln = common.single_active_lane(lanes, m.mask) orelse return .{};
    const bits = m.mask[ln];
    if ((m.value[ln] & ~bits) != 0) return .{};
    const tz: u6 = @intCast(@ctz(bits));
    const wd: u8 = @intCast(@popCount(bits));
    if (wd == 0 or wd > 64 or (bits >> tz) != ir.mask64(wd)) return .{};
    const want_ne = m.negate != invert;
    return .{
        .kind = if (want_ne) 3 else 2,
        .width = wd,
        .off = @intCast(ln * 64 + tz),
        .imm = (m.value[ln] & bits) >> tz,
    };
}

pub const RpnInline = struct {
    guard: InlineGuard = .{},
    body: InlineGuard = .{},
};

pub fn extract_rpn_inline(prog: *const GpuProgram, ops: []const gpu_ir.GpuPredOp) RpnInline {
    assert(ops.len > 0);
    assert(prog.total_bits <= 512);
    const lanes = gpu_ir.kind_lanes(prog.word_kind);
    // Pattern: `~(A /\ B)` -> `[test(A), test(B), and_, not]`. Guard `A`, body `~B`!
    if (ops.len == 4 and ops[0] == .test_ and ops[1] == .test_ and
        ops[2] == .and_ and ops[3] == .not)
    {
        if (ops[0].test_ == .mask) {
            const g = mask_to_pred(lanes, ops[0].test_.mask, false);
            const b = if (g.kind != 0 and ops[1].test_ == .mask)
                mask_to_pred(lanes, ops[1].test_.mask, true)
            else
                InlineGuard{};
            return .{ .guard = g, .body = b };
        }
    }
    if (ops.len == 1 and ops[0] == .test_ and ops[0].test_ == .mask) {
        return .{ .body = mask_to_pred(lanes, ops[0].test_.mask, false) };
    }
    return .{};
}

/// Relocates a self-contained guarded body `ops[body_start .. body_end]` to PC 0 so
/// `split_tape_worklist` can split `G => (B_1 /\ B_2 /\ ...)` into independent sub-conjuncts.
pub fn relocate_guarded_body(
    gpa: std.mem.Allocator,
    ops: []const GpuOp,
    body_start: usize,
) error{OutOfMemory}!?[]GpuOp {
    assert(body_start > 0);
    assert(body_start < ops.len);
    const raw = extract_body_slice(ops, body_start, true) orelse return null;
    if (raw.len < 6) return null;
    const body_end = body_start + raw.len;
    for (raw) |op| {
        const tgt: ?u32 = switch (op) {
            .jump, .jump_if_false, .jump_if_true => |t| t,
            else => null,
        };
        if (tgt) |t| {
            if (t < body_start or t > body_end) return null;
        }
    }
    const out = try gpa.alloc(GpuOp, raw.len);
    for (raw, 0..) |op, k| {
        out[k] = switch (op) {
            .jump => |t| .{ .jump = @intCast(t - body_start) },
            .jump_if_false => |t| .{ .jump_if_false = @intCast(t - body_start) },
            .jump_if_true => |t| .{ .jump_if_true = @intCast(t - body_start) },
            else => op,
        };
    }
    if (!is_conj_tail(out)) {
        gpa.free(out);
        return null;
    }
    return out;
}

// ========================================================================= GuardField Builder

const FieldCand = struct {
    off: u16,
    width: u8,
    count: u8,
};

fn add_field_cand(cands: *[max_conj]FieldCand, n: *usize, g: InlineGuard) void {
    assert(n.* <= max_conj);
    assert(g.kind <= 3);
    if (g.kind == 0 or g.width == 0 or g.width > gf_max_width) return;
    for (cands[0..n.*]) |*c| {
        if (c.off == g.off and c.width == g.width) {
            c.count += 1;
            return;
        }
    }
    if (n.* < max_conj) {
        cands[n.*] = .{ .off = g.off, .width = g.width, .count = 1 };
        n.* += 1;
    }
}

fn find_gf(gfs: []const GuardField, g: InlineGuard) ?usize {
    assert(gfs.len <= max_guard_fields);
    if (g.kind == 0 or g.width == 0 or g.width > gf_max_width) return null;
    for (gfs, 0..) |gf, i| {
        if (gf.off == g.off and gf.width == g.width) return i;
    }
    return null;
}

fn fold_guard_into_gf(gf: *GuardField, g: InlineGuard, cbit: u64) void {
    assert(gf.width == g.width);
    assert(gf.width <= gf_max_width);
    const n_vals: usize = @as(usize, 1) << @intCast(gf.width);
    for (0..n_vals) |v| {
        if (!g.holds_val(@intCast(v))) gf.active[v] &= ~cbit;
    }
}

/// Selects up to `max_guard_fields` most frequent small guard fields (`width <= 5`), populates
/// their branchless `active[32]` bitmasks, and returns per-conjunct residual `guards` + masks.
pub fn build_guard_fields(
    g1s: []const InlineGuard,
    g2s: []const InlineGuard,
    inline_body_mask: u64,
    all_conj_mask: u64,
    gfs_out: *[max_guard_fields]GuardField,
    n_gf_out: *u8,
    guards_out: *[max_conj]InlineGuard,
    extra_guard_mask_out: *u64,
    inline_extra_mask_out: *u64,
) void {
    assert(g1s.len == g2s.len);
    assert(g1s.len <= max_conj);
    var cands: [max_conj]FieldCand = undefined;
    var n_cands: usize = 0;
    for (g1s, g2s) |g1, g2| {
        add_field_cand(&cands, &n_cands, g1);
        add_field_cand(&cands, &n_cands, g2);
    }
    var n_gf: usize = 0;
    while (n_gf < max_guard_fields and n_gf < n_cands) : (n_gf += 1) {
        var best = n_gf;
        for (n_gf + 1..n_cands) |j| {
            if (cands[j].count > cands[best].count) best = j;
        }
        const tmp = cands[n_gf];
        cands[n_gf] = cands[best];
        cands[best] = tmp;
        const c = cands[n_gf];
        gfs_out[n_gf] = .{
            .off = c.off,
            .width = c.width,
            .shift_u6 = @truncate(c.off),
            .wmask = (@as(u64, 1) << @intCast(c.width)) - 1,
            .active = @splat(all_conj_mask),
        };
    }
    n_gf_out.* = @intCast(n_gf);
    var extra_m: u64 = 0;
    var inline_extra_m: u64 = 0;
    for (g1s, g2s, 0..) |g1, g2, ci| {
        const cbit: u64 = @as(u64, 1) << @intCast(ci);
        if ((inline_body_mask & cbit) != 0) assert(g2.kind == 0);
        var leftover: InlineGuard = .{};
        if (find_gf(gfs_out[0..n_gf], g1)) |gi| {
            fold_guard_into_gf(&gfs_out[gi], g1, cbit);
            if (find_gf(gfs_out[0..n_gf], g2)) |gi2| {
                fold_guard_into_gf(&gfs_out[gi2], g2, cbit);
            } else if (g2.kind != 0) {
                leftover = g2;
            }
        } else if (g1.kind != 0) {
            leftover = g1;
        }
        guards_out[ci] = leftover;
        if (leftover.kind != 0) {
            extra_m |= cbit;
            if ((inline_body_mask & cbit) != 0) inline_extra_m |= cbit;
        }
    }
    extra_guard_mask_out.* = extra_m;
    inline_extra_mask_out.* = inline_extra_m;
}

test "gpu_jit_inv_plan_opt: GuardField active table and inline body extraction" {
    const t = std.testing;
    const f_pc: ir.Field = .{ .offset = 0, .width = 4, .max_code = 8 };
    const f_num: ir.Field = .{ .offset = 4, .width = 2, .max_code = 3, .int_base = 0 };
    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 16 }};
    const prog = common.test_prog(
        "OptTest",
        .w64,
        16,
        .{ 0xffff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &.{},
    );

    // Straight-line body `num != 0`
    const body_ne = [_]GpuOp{
        .{ .read_field = .{ .field = f_num, .source = .current } },
        .{ .push = 0 },
        .eq,
        .bool_not,
    };
    const b = match_inline_body(&prog, &body_ne);
    try t.expectEqual(@as(u8, 3), b.kind);
    try t.expectEqual(@as(u16, 4), b.off);
    try t.expectEqual(@as(u64, 0), b.imm);

    // GuardField folds 2 guards on pc[0] into 1 branchless table.
    const g1s = [_]InlineGuard{
        .{ .kind = 2, .width = f_pc.width, .off = f_pc.offset, .imm = 5 },
        .{ .kind = 1, .width = f_pc.width, .off = f_pc.offset, .imm = (1 << 5) | (1 << 6) },
    };
    const g2s = [_]InlineGuard{ .{}, .{} };
    var gfs: [max_guard_fields]GuardField = @splat(.{});
    var n_gf: u8 = 0;
    var guards: [max_conj]InlineGuard = @splat(.{});
    var extra: u64 = 0;
    var inl_extra: u64 = 0;
    build_guard_fields(&g1s, &g2s, 0b11, 0b11, &gfs, &n_gf, &guards, &extra, &inl_extra);
    try t.expectEqual(@as(u8, 1), n_gf);
    try t.expectEqual(@as(u64, 0), extra);
    try t.expectEqual(@as(u64, 0b00), gfs[0].active[0]);
    try t.expectEqual(@as(u64, 0b11), gfs[0].active[5]);
    try t.expectEqual(@as(u64, 0b10), gfs[0].active[6]);
}
