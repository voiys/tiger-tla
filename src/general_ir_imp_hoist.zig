//! Sound `eq_cur_nxt_var` (`UNCHANGED`) hoister for certified implied-action bytecode.
//! Appends `[OPT_COPY]` after `ORIG` inside the same JIT unit so direct callers remain untouched.
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const ir_imp_opt = @import("general_ir_imp_opt.zig");
const ir_packed = @import("general_ir_packed.zig");
const ir_packed_fold = @import("general_ir_packed_fold.zig");
const ir_types = @import("general_ir_types.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const CompiledModel = general_ir.CompiledModel;
const CompiledPred = ir_types.CompiledPred;
const Inst = ir_types.Inst;
const PackedCode = ir_packed.PackedCode;
const PackedSchema = packed_row.PackedSchema;
const ValuePool = value.ValuePool;

const max_unit_len = ir_imp_opt.max_unit_len;
const max_hoist_sites: usize = 32;

const HoistSite = struct {
    pos: u16,
    fail_tgt: u16,
    is_forall: bool = false,
    unch_mask: u64 = 0,
};

fn extract_tail_unch_mask(code: []const Inst, start: usize, end: usize) u64 {
    assert(start <= end);
    assert(end <= code.len);
    if (start >= end) return 0;
    var pure_mask: u64 = 0;
    var pure_ok = true;
    for (code[start..end]) |inst| {
        if (inst.op == .eq_cur_nxt_var and inst.a < 64) {
            pure_mask |= @as(u64, 1) << @intCast(inst.a);
        } else if (inst.op == .jmp_false_keep and inst.a == end) {
            continue;
        } else {
            pure_ok = false;
            break;
        }
    }
    if (pure_ok) return pure_mask;
    if (end - start < 3 or code[end - 1].op != .load_local) return 0;
    const acc = code[end - 1].a;
    var mask: u64 = 0;
    var p = start;
    while (p < end - 1) : (p += 1) {
        if (code[p].op == .eq_cur_nxt_var and code[p].a < 64 and
            code[p + 1].op == .store_local and code[p + 1].a == acc)
        {
            const valid_pos = p == start or
                (p >= start + 2 and code[p - 2].op == .load_local and code[p - 2].a == acc and
                    code[p - 1].op == .jmp_false and code[p - 1].a == p + 2);
            if (valid_pos) mask |= @as(u64, 1) << @intCast(code[p].a);
        }
    }
    return mask;
}

fn find_conj_start(code: []const Inst, is_target: []const bool, end: usize, first_j: usize) ?usize {
    assert(first_j < end);
    assert(end <= code.len);
    var p: usize = first_j;
    while (p > 0) {
        const prev = p - 1;
        switch (code[prev].op) {
            .jmp_true_keep,
            .jmp_false_keep,
            .imp_check,
            .quant_init,
            .quant_next,
            .store_local,
            .clear_locals,
            => return p,
            else => {},
        }
        if (is_target[p]) return p;
        p = prev;
    }
    return 0;
}

fn has_escaped_local(code: []const Inst, start: usize, end: usize) bool {
    assert(start <= end);
    assert(end <= code.len);
    var written: u64 = 0;
    for (code[start..end]) |inst| {
        if (inst.op == .store_local and inst.a < 64) {
            written |= @as(u64, 1) << @intCast(inst.a);
        }
    }
    if (written == 0) return false;
    for (code[end..]) |inst| {
        if (inst.op == .load_local and inst.a < 64 and
            (written & (@as(u64, 1) << @intCast(inst.a))) != 0)
        {
            return true;
        }
    }
    return false;
}

fn leading_unch_mask(code: []const Inst, start: usize, end: usize) u64 {
    assert(start <= end);
    assert(end <= code.len);
    var mask: u64 = 0;
    var p = start;
    while (p + 1 < end and code[p].op == .eq_cur_nxt_var and code[p].a < 64 and
        code[p + 1].op == .jmp_false_keep and code[p + 1].a == end)
    {
        mask |= @as(u64, 1) << @intCast(code[p].a);
        p += 2;
    }
    return mask;
}

fn add_hoist_site(sites: *[max_hoist_sites]HoistSite, n: *usize, s: HoistSite) void {
    assert(n.* <= max_hoist_sites);
    assert(s.unch_mask != 0);
    if (s.fail_tgt <= s.pos) return;
    for (sites[0..n.*]) |*ex| {
        if (ex.pos == s.pos and ex.fail_tgt == s.fail_tgt and ex.is_forall == s.is_forall) {
            ex.unch_mask |= s.unch_mask;
            return;
        }
    }
    if (n.* < max_hoist_sites) {
        sites[n.*] = s;
        n.* += 1;
    }
}

fn has_non_jfk_to_end(code: []const Inst, start: usize, end: usize) bool {
    assert(start <= end);
    assert(end <= code.len);
    for (code[start..end]) |inst| {
        switch (inst.op) {
            .jmp, .jmp_false, .jmp_true, .jmp_true_keep, .imp_check => {
                if (inst.a == end) return true;
            },
            .quant_init => if (inst.b == end) return true,
            .quant_next => if (inst.a == end or inst.b == end) return true,
            else => {},
        }
    }
    return false;
}

fn find_quant_dom_start(code: []const Inst, is_target: []const bool, qpos: usize) ?usize {
    assert(qpos < code.len);
    assert(code[qpos].op == .quant_init);
    var need: i32 = 1;
    var p: usize = qpos;
    var steps: usize = 0;
    while (p > 0 and steps < 10) : (steps += 1) {
        p -= 1;
        if (p + 1 < qpos and is_target[p + 1]) return null;
        const delta: i32 = switch (code[p].op) {
            .load_const, .load_def_cache, .load_packed_const, .load_local => 1,
            .check_set => 0,
            .set_diff => -1,
            .mk_set => 1 - @as(i32, code[p].a),
            else => return null,
        };
        need -= delta;
        if (need == 0) return p;
        if (need < 0) return null;
    }
    return null;
}

fn conj_unch_mask(
    code: []const Inst,
    is_target: []const bool,
    cstart: usize,
    last_j: usize,
    end: usize,
) u64 {
    assert(cstart <= last_j);
    assert(last_j < end);
    var mask = extract_tail_unch_mask(code, last_j + 1, end);
    var i: usize = cstart + 1;
    while (i <= last_j) : (i += 1) {
        if (code[i].op != .jmp_false_keep or code[i].a != end) continue;
        if (code[i - 1].op != .eq_cur_nxt_var or code[i - 1].a >= 64) continue;
        if (is_target[i - 1]) continue;
        const at_conj_boundary = i - 1 == cstart or
            (i >= cstart + 2 and code[i - 2].op == .jmp_false_keep and code[i - 2].a == end);
        if (at_conj_boundary) mask |= @as(u64, 1) << @intCast(code[i - 1].a);
    }
    return mask;
}

fn collect_hoist_sites(
    code: []const Inst,
    is_target: []const bool,
    sites: *[max_hoist_sites]HoistSite,
) usize {
    assert(code.len > 0);
    assert(is_target.len == code.len + 1);
    const body_end = ir_imp_opt.find_body_end(code);
    var n: usize = 0;
    var end: usize = 1;
    while (end <= body_end) : (end += 1) {
        if (!is_target[end]) continue;
        var first_j: usize = code.len;
        var last_j: usize = 0;
        var count_j: usize = 0;
        for (0..end) |i| {
            if (code[i].op == .jmp_false_keep and code[i].a == end) {
                if (first_j == code.len) first_j = i;
                last_j = i;
                count_j += 1;
            }
        }
        if (count_j == 0 or last_j + 1 >= end) continue;
        const cstart = find_conj_start(code, is_target, end, first_j) orelse continue;
        if (cstart >= last_j or has_escaped_local(code, cstart, end)) continue;
        if (has_non_jfk_to_end(code, cstart, end)) continue;
        const all_unch = conj_unch_mask(code, is_target, cstart, last_j, end);
        if (all_unch == 0) continue;
        const add_mask = all_unch & ~leading_unch_mask(code, cstart, end);
        if (add_mask == 0) continue;
        if (cstart >= 2 and code[cstart - 1].op == .quant_init and code[cstart - 1].flags == 0 and
            end < code.len and code[end].op == .quant_next and
            code[end].b == cstart and code[end].a == code[cstart - 1].b)
        {
            if (find_quant_dom_start(code, is_target, cstart - 1)) |dstart| {
                add_hoist_site(sites, &n, .{
                    .pos = @intCast(dstart),
                    .fail_tgt = code[cstart - 1].b,
                    .is_forall = false,
                    .unch_mask = add_mask,
                });
                continue;
            }
        }
        add_hoist_site(sites, &n, .{
            .pos = @intCast(cstart),
            .fail_tgt = @intCast(end),
            .is_forall = false,
            .unch_mask = add_mask,
        });
    }
    return n;
}

fn sites_conflict(sites: []const HoistSite) bool {
    assert(sites.len <= max_hoist_sites);
    assert(@sizeOf(HoistSite) <= 24);
    for (sites) |a| {
        for (sites) |b| {
            if (a.fail_tgt == b.pos) return true;
        }
    }
    return false;
}

fn raw_var_mask(schema: *const PackedSchema) u64 {
    assert(schema.active);
    assert(schema.n_vars <= 64);
    var mask: u64 = 0;
    for (0..schema.n_vars) |vi| {
        const st: usize = schema.var_slot_start[vi];
        const cnt: usize = schema.var_slot_count[vi];
        var all_raw = cnt > 0;
        for (st..st + cnt) |si| {
            if (!schema.slot_is_raw[si]) {
                all_raw = false;
                break;
            }
        }
        if (all_raw) mask |= @as(u64, 1) << @intCast(vi);
    }
    return mask;
}

fn emit_hoisted_body(
    body: []const Inst,
    orig_spans: []const u32,
    sites: []const HoistSite,
    out: *PackedCode.BuildOut,
) error{OutOfMemory}!void {
    assert(body.len == orig_spans.len);
    assert(sites.len > 0);
    const orig_len = body.len;
    var opt_code: [max_unit_len * 2]Inst = undefined;
    var opt_spans: [max_unit_len * 2]u32 = undefined;
    var old_to_new: [max_unit_len + 1]u16 = undefined;
    var wlen: usize = 0;
    for (0..orig_len) |i| {
        if (wlen + 64 >= opt_code.len) return;
        old_to_new[i] = @intCast(orig_len + wlen);
        for (sites) |s| {
            if (s.pos != i) continue;
            var m = s.unch_mask;
            while (m != 0) : (m &= m - 1) {
                const vi: u16 = @intCast(@ctz(m));
                opt_code[wlen] = .{ .op = .eq_cur_nxt_var, .a = vi };
                opt_spans[wlen] = orig_spans[i];
                opt_code[wlen + 1] = .{
                    .op = if (s.is_forall) .imp_check else .jmp_false_keep,
                    .a = s.fail_tgt,
                };
                opt_spans[wlen + 1] = orig_spans[i];
                wlen += 2;
            }
        }
        opt_code[wlen] = body[i];
        opt_spans[wlen] = orig_spans[i];
        wlen += 1;
    }
    old_to_new[orig_len] = @intCast(orig_len + wlen);
    if (orig_len + wlen >= std.math.maxInt(u16)) return;
    ir_packed_fold.remap_jump_targets(opt_code[0..wlen], old_to_new[0 .. orig_len + 1]);
    try out.code.appendSlice(out.gpa, opt_code[0..wlen]);
    try out.spans.appendSlice(out.gpa, opt_spans[0..wlen]);
}

/// Appends `[OPT_COPY]` directly after the specialized implied action at `out_entry` when
/// certified and hoisting yields >= 1 site. Direct callers still execute `out_entry..orig_end`
/// unmodified; certified fast paths jump to `out_entry + orig_len` inside the same JIT unit.
pub fn try_append_hoisted_in_place(
    model: *const CompiledModel,
    schema: *const PackedSchema,
    pool: *const ValuePool,
    cp: CompiledPred,
    out_entry: u32,
    out: *PackedCode.BuildOut,
) error{OutOfMemory}!void {
    assert(schema.active);
    assert(out_entry <= out.code.items.len);
    const orig_len = out.code.items.len - out_entry;
    if (orig_len < 4 or orig_len > max_unit_len) return;
    const body = out.code.items[out_entry..][0..orig_len];
    const plan = ir_imp_opt.certify_imp_unit(
        model,
        schema,
        pool,
        out.def_cache,
        out.extra_consts.items,
        cp,
        body,
    );
    if (!plan.certified) return;
    const safe_mask = plan.need_bool_mask | plan.need_small_int_mask | plan.need_str_mask |
        raw_var_mask(schema);
    if (safe_mask == 0) return;
    var is_tgt: [max_unit_len + 1]bool = @splat(false);
    ir_packed_fold.mark_jump_targets(body, is_tgt[0 .. orig_len + 1]);
    var sites: [max_hoist_sites]HoistSite = undefined;
    const raw_ns = collect_hoist_sites(body, is_tgt[0 .. orig_len + 1], &sites);
    var ns: usize = 0;
    for (sites[0..raw_ns]) |s| {
        const m = s.unch_mask & safe_mask;
        if (m == 0) continue;
        sites[ns] = s;
        sites[ns].unch_mask = m;
        ns += 1;
    }
    if (ns == 0 or sites_conflict(sites[0..ns])) return;
    const orig_spans = out.spans.items[out_entry..][0..orig_len];
    try emit_hoisted_body(body, orig_spans, sites[0..ns], out);
}
