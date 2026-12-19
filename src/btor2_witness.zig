//! BTOR2 witness parser and topological DAG circuit simulator.
const std = @import("std");
const assert = std.debug.assert;
const btor2_limits = @import("btor2_limits.zig");
const btor2_types = @import("btor2_types.zig");
const intern = @import("intern.zig");

const Allocator = std.mem.Allocator;
const BtorError = btor2_types.BtorError;
const BtorNode = btor2_types.BtorNode;
const Bv256 = btor2_types.Bv256;
const ExportedModel = btor2_types.ExportedModel;
const InputMeta = btor2_types.InputMeta;
const StateFieldMeta = btor2_types.StateFieldMeta;
const invalid = intern.invalid_id;
const max_bv_bits = btor2_types.max_bv_bits;
const max_solver_output = btor2_limits.max_solver_output;
const max_witness_frames = btor2_limits.max_witness_frames;

// ==================================================================== BTOR2 witness parser

pub const WitnessVerdict = enum(u8) { sat, unsat, unknown };

pub const BitAssign = struct {
    idx: u32,
    val: Bv256,
    width: u32,
};

pub const WitnessFrame = struct {
    frame: u32,
    states: []BitAssign = &.{},
    inputs: []BitAssign = &.{},
};

pub const ParsedWitness = struct {
    verdict: WitnessVerdict = .unknown,
    bad_idx: u32 = 0,
    unsat_mask: u64 = 0,
    whole_unsat: bool = false,
    frames: []WitnessFrame = &.{},
    arena: *std.heap.ArenaAllocator,

    pub fn deinit(self: *ParsedWitness, gpa: Allocator) void {
        assert(self.arena.child_allocator.vtable == gpa.vtable);
        assert(self.frames.len <= max_witness_frames);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }
};

const FrameBuilder = struct {
    states: std.ArrayList(BitAssign) = .empty,
    inputs: std.ArrayList(BitAssign) = .empty,
};

pub fn parse_witness(gpa: Allocator, text: []const u8, bad_count: u32) BtorError!ParsedWitness {
    assert(text.len <= max_solver_output);
    assert(bad_count <= 64);
    const arena = try gpa.create(std.heap.ArenaAllocator);
    errdefer gpa.destroy(arena);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const alloc = arena.allocator();
    var out: ParsedWitness = .{ .arena = arena };
    var fbuilders: std.ArrayList(FrameBuilder) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var in_sat = false;
    var expecting_prop: enum(u8) { none, sat_prop, unsat_prop } = .none;
    var cur_section: enum(u8) { none, state, input } = .none;
    var cur_frame: u32 = 0;
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == ';' or line[0] == '[') continue;
        if (in_sat) {
            if (std.mem.eql(u8, line, ".")) break;
            if (expecting_prop == .sat_prop) {
                if (parse_bad_token(line)) |bidx| {
                    out.bad_idx = bidx;
                    expecting_prop = .none;
                    continue;
                }
            }
            if (line[0] == '#' or line[0] == '@') {
                expecting_prop = .none;
                cur_section = if (line[0] == '#') .state else .input;
                cur_frame = std.fmt.parseUnsigned(u32, line[1..], 10) catch
                    return error.WitnessInvalid;
                try ensure_frame_count(alloc, &fbuilders, cur_frame + 1);
                continue;
            }
            if (cur_section != .none) {
                if (try parse_assign_line(line)) |asg| {
                    if (cur_section == .state) {
                        try fbuilders.items[cur_frame].states.append(alloc, asg);
                    } else {
                        try fbuilders.items[cur_frame].inputs.append(alloc, asg);
                    }
                }
            }
            continue;
        }
        if (expecting_prop == .unsat_prop) {
            if (parse_bad_token(line)) |bidx| {
                if (bidx < 64) out.unsat_mask |= @as(u64, 1) << @intCast(bidx);
                expecting_prop = .none;
                continue;
            }
            out.whole_unsat = true;
            expecting_prop = .none;
        }
        if (is_verdict_token(line, "sat")) {
            out.verdict = .sat;
            in_sat = true;
            expecting_prop = .sat_prop;
        } else if (is_verdict_token(line, "unsat")) {
            expecting_prop = .unsat_prop;
        }
    }
    if (!in_sat and expecting_prop == .unsat_prop) out.whole_unsat = true;
    try finalize_parsed_witness(alloc, &out, fbuilders.items, bad_count);
    return out;
}

fn finalize_parsed_witness(
    alloc: Allocator,
    out: *ParsedWitness,
    fbuilders: []const FrameBuilder,
    bad_count: u32,
) BtorError!void {
    assert(fbuilders.len <= max_witness_frames);
    assert(bad_count <= 64);
    if (out.verdict == .sat) {
        const frames = try alloc.alloc(WitnessFrame, fbuilders.len);
        for (fbuilders, 0..) |fb, i| {
            frames[i] = .{
                .frame = @intCast(i),
                .states = fb.states.items,
                .inputs = fb.inputs.items,
            };
        }
        out.frames = frames;
        return;
    }
    const need_mask: u64 = if (bad_count == 0)
        0
    else if (bad_count == 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(bad_count)) - 1;
    if (out.whole_unsat or (bad_count > 0 and (out.unsat_mask & need_mask) == need_mask)) {
        out.verdict = .unsat;
    }
}

fn ensure_frame_count(
    alloc: Allocator,
    list: *std.ArrayList(FrameBuilder),
    needed: u32,
) BtorError!void {
    assert(needed >= 1);
    if (needed > max_witness_frames) return error.WitnessInvalid;
    while (list.items.len < needed) {
        try list.append(alloc, .{});
    }
    assert(list.items.len >= needed);
}

fn is_verdict_token(line: []const u8, target: []const u8) bool {
    assert(target.len >= 3);
    assert(line.len < max_solver_output);
    if (std.ascii.eqlIgnoreCase(line, target)) return true;
    if (std.mem.startsWith(u8, line, "result:")) {
        const rest = std.mem.trim(u8, line["result:".len..], " \t");
        return std.ascii.eqlIgnoreCase(rest, target);
    }
    if (std.ascii.eqlIgnoreCase(target, "unsat") and line.len > 6 and
        std.ascii.startsWithIgnoreCase(line, "unsat("))
    {
        return true;
    }
    return false;
}

fn parse_bad_token(line: []const u8) ?u32 {
    assert(line.len > 0);
    var it = std.mem.tokenizeAny(u8, line, " \t");
    const tok = it.next() orelse return null;
    if (tok.len < 2 or tok[0] != 'b') return null;
    const idx = std.fmt.parseUnsigned(u32, tok[1..], 10) catch return null;
    assert(idx < std.math.maxInt(u32));
    return idx;
}

fn parse_assign_line(line: []const u8) BtorError!?BitAssign {
    assert(line.len > 0);
    var it = std.mem.tokenizeAny(u8, line, " \t");
    const idx_tok = it.next() orelse return null;
    const bits_tok = it.next() orelse return null;
    const idx = std.fmt.parseUnsigned(u32, idx_tok, 10) catch return null;
    const val = try Bv256.parse_bin(bits_tok);
    assert(bits_tok.len <= max_bv_bits);
    return .{ .idx = idx, .val = val, .width = @intCast(bits_tok.len) };
}

// ==================================================================== Topological DAG simulator

pub const FrameStates = struct {
    values: []Bv256,
};

pub fn simulate_witness(
    gpa: Allocator,
    model: *const ExportedModel,
    witness: *const ParsedWitness,
) BtorError![]FrameStates {
    assert(model.nodes.len > 0);
    assert(witness.verdict == .sat);
    const frame_count = @max(@as(usize, 1), witness.frames.len);
    const out = try gpa.alloc(FrameStates, frame_count);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |fs| gpa.free(fs.values);
        gpa.free(out);
    }
    const vals = try gpa.alloc(Bv256, model.nodes.len + 1);
    defer gpa.free(vals);
    @memset(vals, .{});
    const state_vals = try gpa.alloc(Bv256, model.states.len);
    defer gpa.free(state_vals);
    @memset(state_vals, .{});
    const next_vals = try gpa.alloc(Bv256, model.states.len);
    defer gpa.free(next_vals);
    const nid_to_state = try build_nid_index(gpa, model.nodes.len + 1, model.states);
    defer gpa.free(nid_to_state);
    const nid_to_input = try build_input_nid_index(gpa, model.nodes.len + 1, model.inputs);
    defer gpa.free(nid_to_input);
    const input_vals = try gpa.alloc(Bv256, model.inputs.len);
    defer gpa.free(input_vals);

    for (0..frame_count) |f| {
        @memset(input_vals, .{});
        if (f < witness.frames.len) {
            for (witness.frames[f].inputs) |ia| {
                if (ia.idx < input_vals.len) input_vals[ia.idx] = ia.val;
            }
        }
        if (f == 0) {
            eval_dag_init(model.nodes, vals, nid_to_state, state_vals);
        }
        if (f < witness.frames.len) {
            for (witness.frames[f].states) |sa| {
                if (sa.idx < state_vals.len) {
                    state_vals[sa.idx] = sa.val.mask(model.states[sa.idx].width);
                }
            }
        }
        out[f] = .{ .values = try gpa.dupe(Bv256, state_vals) };
        built += 1;
        @memcpy(next_vals, state_vals);
        eval_dag_step(
            model.nodes,
            vals,
            nid_to_state,
            nid_to_input,
            state_vals,
            input_vals,
            next_vals,
        );
        @memcpy(state_vals, next_vals);
    }
    return out;
}

pub fn free_frame_states(gpa: Allocator, frames: []FrameStates) void {
    assert(frames.len <= max_witness_frames);
    var freed: usize = 0;
    for (frames) |fs| {
        gpa.free(fs.values);
        freed += 1;
    }
    assert(freed == frames.len);
    gpa.free(frames);
}

fn build_nid_index(gpa: Allocator, cap: usize, states: []const StateFieldMeta) BtorError![]u32 {
    assert(cap > 1);
    const idx = try gpa.alloc(u32, cap);
    @memset(idx, invalid);
    for (states) |s| {
        assert(s.nid < cap);
        idx[s.nid] = s.state_idx;
    }
    return idx;
}

fn build_input_nid_index(gpa: Allocator, cap: usize, inputs: []const InputMeta) BtorError![]u32 {
    assert(cap > 1);
    const idx = try gpa.alloc(u32, cap);
    @memset(idx, invalid);
    for (inputs) |inp| {
        assert(inp.nid < cap);
        idx[inp.nid] = inp.input_idx;
    }
    return idx;
}

fn eval_dag_init(
    nodes: []const BtorNode,
    vals: []Bv256,
    nid_to_state: []const u32,
    state_vals: []Bv256,
) void {
    assert(vals.len == nodes.len + 1);
    assert(nid_to_state.len == vals.len);
    for (nodes) |n| {
        switch (n.op) {
            .sort_bitvec, .input, .state, .next, .bad, .constraint => {},
            .init => {
                const sidx = nid_to_state[n.a];
                if (sidx != invalid) state_vals[sidx] = vals[n.b].mask(n.width);
            },
            else => vals[n.nid] = eval_comb_node(nodes, n, vals),
        }
    }
}

fn eval_dag_step(
    nodes: []const BtorNode,
    vals: []Bv256,
    nid_to_state: []const u32,
    nid_to_input: []const u32,
    state_vals: []const Bv256,
    input_vals: []const Bv256,
    next_vals: []Bv256,
) void {
    assert(vals.len == nodes.len + 1);
    assert(next_vals.len == state_vals.len);
    for (nodes) |n| {
        switch (n.op) {
            .sort_bitvec, .init, .bad, .constraint => {},
            .state => {
                const sidx = nid_to_state[n.nid];
                if (sidx != invalid) vals[n.nid] = state_vals[sidx].mask(n.width);
            },
            .input => {
                const iidx = nid_to_input[n.nid];
                if (iidx != invalid) vals[n.nid] = input_vals[iidx].mask(n.width);
            },
            .next => {
                const sidx = nid_to_state[n.a];
                if (sidx != invalid) next_vals[sidx] = vals[n.b].mask(n.width);
            },
            else => vals[n.nid] = eval_comb_node(nodes, n, vals),
        }
    }
}

fn eval_comb_node(nodes: []const BtorNode, n: BtorNode, vals: []const Bv256) Bv256 {
    assert(n.nid >= 1);
    assert(n.nid < vals.len);
    assert(n.width >= 1);
    assert(n.width <= max_bv_bits);
    return switch (n.op) {
        .zero => .{},
        .one => Bv256.from_u64(1),
        .ones => (Bv256{}).bit_not(n.width),
        .constd => Bv256.from_u64(n.val).mask(n.width),
        .const_bin => Bv256.parse_bin(n.bits) catch .{},
        .not_op => vals[n.a].bit_not(n.width),
        .neg => Bv256.from_u64(0 -% vals[n.a].words[0]).mask(n.width),
        .slice => vals[n.a].slice_bits(n.b, n.c),
        .uext => vals[n.a].mask(n.width),
        .sext => eval_sext(vals[n.a], n.width - n.b, n.width),
        .eq => Bv256.from_u64(@intFromBool(Bv256.eql(vals[n.a], vals[n.b]))),
        .neq => Bv256.from_u64(@intFromBool(!Bv256.eql(vals[n.a], vals[n.b]))),
        .and_op => Bv256.bit_and(vals[n.a], vals[n.b]).mask(n.width),
        .or_op => Bv256.bit_or(vals[n.a], vals[n.b]).mask(n.width),
        .xor_op => Bv256.bit_xor(vals[n.a], vals[n.b]).mask(n.width),
        .implies => Bv256.from_u64(@intFromBool(vals[n.a].is_zero() or !vals[n.b].is_zero())),
        .iff => Bv256.from_u64(@intFromBool(vals[n.a].is_zero() == vals[n.b].is_zero())),
        .ite => if (!vals[n.a].is_zero()) vals[n.b] else vals[n.c],
        .sll => vals[n.a].shl(@intCast(@min(vals[n.b].words[0], max_bv_bits)), n.width),
        .srl => vals[n.a].shr(@intCast(@min(vals[n.b].words[0], max_bv_bits)), n.width),
        else => eval_arith_cmp_node(nodes, n, vals),
    };
}

fn eval_sext(v: Bv256, src_w: u32, dst_w: u32) Bv256 {
    assert(src_w >= 1);
    assert(src_w <= dst_w);
    assert(dst_w <= max_bv_bits);
    var out = v.mask(src_w);
    if (out.get_bit(src_w - 1)) {
        var i: u32 = src_w;
        while (i < dst_w) : (i += 1) out.set_bit(i);
    }
    return out;
}

fn eval_arith_cmp_node(nodes: []const BtorNode, n: BtorNode, vals: []const Bv256) Bv256 {
    assert(n.a >= 1);
    assert(n.a < vals.len);
    assert(n.b >= 1);
    assert(n.b < vals.len);
    const aw = vals[n.a].words[0];
    const bw = vals[n.b].words[0];
    const op_w = nodes[n.a - 1].width;
    const sa = if (op_w <= 64) vals[n.a].as_signed(op_w) else 0;
    const sb = if (op_w <= 64) vals[n.b].as_signed(op_w) else 0;
    return switch (n.op) {
        .ult => Bv256.from_u64(@intFromBool(bv_ult(vals[n.a], vals[n.b]))),
        .ulte => Bv256.from_u64(@intFromBool(!bv_ult(vals[n.b], vals[n.a]))),
        .ugt => Bv256.from_u64(@intFromBool(bv_ult(vals[n.b], vals[n.a]))),
        .ugte => Bv256.from_u64(@intFromBool(!bv_ult(vals[n.a], vals[n.b]))),
        .slt => Bv256.from_u64(@intFromBool(sa < sb)),
        .slte => Bv256.from_u64(@intFromBool(sa <= sb)),
        .sgt => Bv256.from_u64(@intFromBool(sa > sb)),
        .sgte => Bv256.from_u64(@intFromBool(sa >= sb)),
        .add => Bv256.from_u64(aw +% bw).mask(n.width),
        .sub => Bv256.from_u64(aw -% bw).mask(n.width),
        .mul => Bv256.from_u64(aw *% bw).mask(n.width),
        .sdiv => eval_sdiv(vals[n.a], vals[n.b], n.width),
        .smod => eval_smod(vals[n.a], vals[n.b], n.width),
        else => .{},
    };
}

fn bv_ult(a: Bv256, b: Bv256) bool {
    assert(a.words.len == 4);
    assert(b.words.len == 4);
    var i: usize = 4;
    while (i > 0) {
        i -= 1;
        if (a.words[i] != b.words[i]) return a.words[i] < b.words[i];
    }
    return false;
}

fn eval_sdiv(a: Bv256, b: Bv256, w: u32) Bv256 {
    assert(w >= 1);
    assert(w <= 64);
    const sa = a.as_signed(w);
    const sb = b.as_signed(w);
    if (sb == 0) return (Bv256{}).bit_not(w);
    if (sa == std.math.minInt(i64) and sb == -1) return a.mask(w);
    return Bv256.from_u64(@bitCast(@divTrunc(sa, sb))).mask(w);
}

fn eval_smod(a: Bv256, b: Bv256, w: u32) Bv256 {
    assert(w >= 1);
    assert(w <= 64);
    const sa = a.as_signed(w);
    const sb = b.as_signed(w);
    if (sb == 0) return a.mask(w);
    if (sb > 0) return Bv256.from_u64(@bitCast(@mod(sa, sb))).mask(w);
    const r = @rem(sa, sb);
    const adj = if (r > 0) r + sb else r;
    return Bv256.from_u64(@bitCast(adj)).mask(w);
}
