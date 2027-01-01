//! Single-pass raw NDJSON ingestion, base-schema replay, and exact layered consistency DAG
//! construction for `ttla observe` (`src/trace_observe.zig`, `src/trace_observe_dag.zig`).

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const json_doc = @import("json_doc.zig");
const json_parse = @import("json_parse.zig");
const mem_util = @import("mem_util.zig");
const trace_engine = @import("trace_engine.zig");
const trace_ingest = @import("trace_ingest.zig");
const trace_observe = @import("trace_observe.zig");
const trace_observe_dag = @import("trace_observe_dag.zig");
const trace_parse = @import("trace_parse.zig");
const trace_step = @import("trace_step.zig");
const trace_types = @import("trace_types.zig");

const Allocator = std.mem.Allocator;
const CompactDag = trace_observe_dag.CompactDag;
const Engine = trace_engine.Engine;
const JsonDoc = json_doc.JsonDoc;
const ModelEnv = eval.ModelEnv;
const ObserveOptions = trace_observe.ObserveOptions;
const ReplayVerdict = trace_observe_dag.ReplayVerdict;
const TraceResult = trace_types.TraceResult;
const VmExec = general_ir.VmExec;
const max_dag_edges = trace_observe_dag.max_dag_edges;
const max_dag_nodes = trace_observe_dag.max_dag_nodes;
const max_hnodes_per_layer = trace_observe_dag.max_hnodes_per_layer;
const none_u32 = trace_types.none_u32;

pub const FieldMaps = struct {
    base_flag: []bool,
    var_to_cand: []u32,
    cand_to_var: []u32,

    pub fn init(
        gpa: Allocator,
        env: *const ModelEnv,
        base: []const []const u8,
        cand: []const []const u8,
    ) Allocator.Error!FieldMaps {
        assert(env.frozen);
        const n = env.var_count();
        assert(cand.len <= 1024);
        const base_flag = try gpa.alloc(bool, n);
        errdefer gpa.free(base_flag);
        @memset(base_flag, false);
        for (base) |name| {
            const sid = env.strings.lookup(name).?;
            base_flag[env.var_index.get(sid).?] = true;
        }
        const var_to_cand = try gpa.alloc(u32, n);
        errdefer gpa.free(var_to_cand);
        @memset(var_to_cand, none_u32);
        const cand_to_var = try gpa.alloc(u32, cand.len);
        errdefer gpa.free(cand_to_var);
        for (cand, 0..) |name, cj| {
            const sid = env.strings.lookup(name).?;
            const vi = env.var_index.get(sid).?;
            var_to_cand[vi] = @intCast(cj);
            cand_to_var[cj] = vi;
        }
        return .{
            .base_flag = base_flag,
            .var_to_cand = var_to_cand,
            .cand_to_var = cand_to_var,
        };
    }

    pub fn deinit(self: *FieldMaps, gpa: Allocator) void {
        assert(self.base_flag.len == self.var_to_cand.len);
        assert(self.cand_to_var.len <= 1024);
        gpa.free(self.base_flag);
        gpa.free(self.var_to_cand);
        gpa.free(self.cand_to_var);
        self.* = undefined;
    }
};

pub const BaseReplayOut = struct {
    verdict: ReplayVerdict,
    dag: ?CompactDag = null,
    dag_overflowed: bool = false,
};

/// Replays `trace_src` once under `base_schema` using `VmExec` + fused hidden-step BFS,
/// optionally capturing `witness_out` and building the exact `CompactDag` with candidate
/// mismatch bitsets in the same single pass (zero `project_ndjson` serialize/re-parse).
pub fn replay_and_build_dag(
    gpa: Allocator,
    env: *ModelEnv,
    vm: *VmExec,
    trace_src: []const u8,
    maps: *const FieldMaps,
    opts: ObserveOptions,
    want_dag: bool,
    want_ok_witness: bool,
    witness_out: ?*TraceResult,
) Allocator.Error!BaseReplayOut {
    assert(env.frozen);
    assert(maps.base_flag.len == env.var_count());
    var doc: JsonDoc = .{};
    defer doc.deinit(gpa);
    var eng = Engine.init(gpa, env, &doc, opts.trace_opts);
    defer eng.deinit();
    var scratch: trace_step.StepScratch = .{};
    defer scratch.deinit(gpa);
    var cand_obs: std.ArrayList(u32) = .empty;
    defer cand_obs.deinit(gpa);
    var rec: DagRecorder = .{ .gpa = gpa };
    defer rec.deinit();

    try eng.field_seen.appendNTimes(gpa, false, eng.n);
    try eng.field_omitted.appendNTimes(gpa, false, eng.n);
    if (!try ingest_observe_ndjson(&eng, trace_src, maps, opts.keep_actions, &cand_obs)) {
        return .{ .verdict = .parse_error };
    }
    if (eng.obs.items.len == 0) return .{ .verdict = .parse_error };
    if (try eng.check_assumes()) |err_res| {
        return finish_err_verdict(gpa, err_res, witness_out);
    }
    if (eng.is_cancelled()) {
        return finish_err_verdict(gpa, try eng.make_cancelled(0), witness_out);
    }
    if (try trace_step.load_initial_vm(&eng, vm, null)) |err_res| {
        return finish_err_verdict(gpa, err_res, witness_out);
    }
    const build_dag = want_dag and maps.cand_to_var.len > 0;
    if (try step_all_layers(&eng, vm, &scratch, &rec, build_dag)) |err_res| {
        return finish_err_verdict(gpa, err_res, witness_out);
    }
    var out_dag: ?CompactDag = null;
    if (build_dag and !rec.overflowed) {
        out_dag = try build_compact_dag(gpa, &eng, &rec, cand_obs.items, maps.cand_to_var);
        if (out_dag == null) rec.overflowed = true;
    }
    errdefer if (out_dag) |*d| d.deinit(gpa);
    if (want_ok_witness) {
        if (witness_out) |wo| wo.* = try eng.finish_ok();
    }
    if (env.drivers.items.len == 0) env.reset_scratch();
    return .{
        .verdict = .accepted,
        .dag = out_dag,
        .dag_overflowed = build_dag and rec.overflowed,
    };
}

fn finish_err_verdict(
    gpa: Allocator,
    res_in: TraceResult,
    witness_out: ?*TraceResult,
) BaseReplayOut {
    var res = res_in;
    assert(res.status != .ok);
    const verdict: ReplayVerdict = switch (res.status) {
        .ok => unreachable,
        .diverged => .rejected,
        .parse_error => .parse_error,
        else => .runtime_error,
    };
    if (witness_out) |wo| {
        wo.* = res;
    } else {
        res.deinit(gpa);
    }
    assert(verdict != .accepted);
    return .{ .verdict = verdict };
}

fn ingest_observe_ndjson(
    eng: *Engine,
    src: []const u8,
    maps: *const FieldMaps,
    keep_actions: bool,
    cand_obs: *std.ArrayList(u32),
) Allocator.Error!bool {
    assert(eng.obs.items.len == 0);
    assert(maps.base_flag.len == eng.n);
    eng.doc.src = src;
    var jp = json_parse.Parser.init(eng.gpa);
    defer jp.deinit();
    var fail: json_parse.Failure = .{};
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw_line| {
        if (std.mem.trim(u8, raw_line, " \t\r").len == 0) continue;
        const line_start = @intFromPtr(raw_line.ptr) - @intFromPtr(src.ptr);
        const line_end = line_start + raw_line.len;
        const proj_line: u32 = @intCast(eng.obs.items.len + 1);
        const root = jp.parse_span(
            eng.doc,
            line_start,
            line_end,
            trace_parse.parse_opts(proj_line),
            &fail,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };
        if (!try ingest_observe_line(eng, root, proj_line, maps, keep_actions, cand_obs)) {
            return false;
        }
    }
    return true;
}

fn ingest_observe_line(
    eng: *Engine,
    root: u32,
    proj_line: u32,
    maps: *const FieldMaps,
    keep_actions: bool,
    cand_obs: *std.ArrayList(u32),
) Allocator.Error!bool {
    assert(proj_line >= 1);
    assert(eng.obs_vals.items.len == eng.obs.items.len * eng.n);
    if (eng.doc.node(root).kind != .obj) return false;
    var action: u32 = none_u32;
    var args: u32 = none_u32;
    const state_obj = eng.doc.get(root, "state");
    if (keep_actions) {
        if (!extract_hint_nodes(eng.doc, root, &action, &args)) return false;
    }
    const target_obj = if (state_obj) |so| blk: {
        if (eng.doc.node(so).kind != .obj) return false;
        break :blk so;
    } else root;
    const base: u32 = @intCast(eng.obs_vals.items.len);
    const m = maps.cand_to_var.len;
    const cbase = cand_obs.items.len;
    try eng.obs_vals.appendNTimes(eng.gpa, none_u32, eng.n);
    try cand_obs.appendNTimes(eng.gpa, none_u32, m);
    try eng.obs.append(eng.gpa, .{
        .line = proj_line,
        .root = root,
        .action = action,
        .args = args,
        .vals = base,
    });
    const count = eng.doc.entry_count(target_obj);
    var k: u32 = 0;
    while (k < count) : (k += 1) {
        const key = eng.doc.entry_key(target_obj, k);
        if (state_obj == null and trace_ingest.is_envelope_key(key)) continue;
        const vi = eng.var_named(key) orelse continue;
        const val_id = eng.doc.entry_val(target_obj, k);
        if (maps.base_flag[vi]) {
            eng.obs_vals.items[base + vi] = val_id;
            eng.field_seen.items[vi] = true;
        }
        const cj = maps.var_to_cand[vi];
        if (cj != none_u32) cand_obs.items[cbase + cj] = val_id;
    }
    for (0..eng.n) |vi| {
        if (eng.obs_vals.items[base + vi] == none_u32) eng.field_omitted.items[vi] = true;
    }
    return true;
}

fn extract_hint_nodes(doc: *const JsonDoc, root: u32, action: *u32, args: *u32) bool {
    assert(doc.node(root).kind == .obj);
    assert(action.* == none_u32);
    if (doc.get(root, "action")) |a| {
        const k = doc.node(a).kind;
        if (k == .str) {
            action.* = a;
        } else if (k != .null) {
            return false;
        }
    }
    if (doc.get(root, "args")) |a| {
        const k = doc.node(a).kind;
        if (k == .arr or k == .obj) {
            args.* = a;
        } else if (k != .null) {
            return false;
        }
    }
    return true;
}

fn step_all_layers(
    eng: *Engine,
    vm: *VmExec,
    scratch: *trace_step.StepScratch,
    rec: *DagRecorder,
    build_dag: bool,
) Allocator.Error!?TraceResult {
    assert(eng.obs.items.len > 0);
    assert(eng.nodes.items.len >= eng.frontier.items.len);
    const hook: trace_step.DagHook = .{
        .ctx = @ptrCast(rec),
        .on_hidden_edge = DagRecorder.cb_hidden_edge,
        .on_match_slot = DagRecorder.cb_match_slot,
        .on_before_filter = DagRecorder.cb_before_filter,
    };
    var oi: u32 = 0;
    while (oi < eng.obs.items.len) : (oi += 1) {
        if (eng.is_cancelled()) return try eng.make_cancelled(oi);
        const rec_active = build_dag and !rec.overflowed;
        if (oi == 0) {
            if (try trace_step.step_obs_vm(eng, vm, scratch, 0)) |err_res| return err_res;
            if (rec_active) try rec.record_layer0(eng.frontier.items);
        } else {
            if (rec_active) try rec.begin_layer(eng);
            const hk: ?*const trace_step.DagHook = if (rec_active and !rec.overflowed)
                &hook
            else
                null;
            if (try trace_step.step_obs_vm_hook(eng, vm, scratch, oi, hk)) |err_res| return err_res;
            if (rec_active and !rec.overflowed) {
                try rec.finish_layer(eng.opts.max_hidden_steps, eng.frontier.items);
            }
        }
    }
    return null;
}

const CsrBuf = struct {
    off: std.ArrayList(u32) = .empty,
    dst: std.ArrayList(u32) = .empty,

    fn deinit(self: *CsrBuf, gpa: Allocator) void {
        assert(self.off.items.len <= self.off.capacity);
        assert(self.dst.items.len <= self.dst.capacity);
        mem_util.deinit_fields(self, gpa);
    }
};

const ReachBuf = struct {
    any: std.ArrayList(u64) = .empty,
    cur: std.ArrayList(u64) = .empty,
    nxt: std.ArrayList(u64) = .empty,
    v_src: std.ArrayList(u64) = .empty,

    fn deinit(self: *ReachBuf, gpa: Allocator) void {
        assert(self.any.items.len == self.cur.items.len);
        assert(self.cur.items.len == self.nxt.items.len);
        mem_util.deinit_fields(self, gpa);
    }
};

const DagRecorder = struct {
    gpa: Allocator,
    overflowed: bool = false,
    layer_offsets: std.ArrayList(u32) = .empty,
    layer_edge_offsets: std.ArrayList(u32) = .empty,
    node_eng_id: std.ArrayList(u32) = .empty,
    raw_edge_u: std.ArrayList(u32) = .empty,
    raw_edge_v: std.ArrayList(u32) = .empty,

    prev_layer_start: u32 = 0,
    prev_layer_len: u32 = 0,
    hnode_count: u32 = 0,
    nid_to_hnode: std.ArrayList(u32) = .empty,
    h_edge_from: std.ArrayList(u32) = .empty,
    h_edge_to: std.ArrayList(u32) = .empty,
    m_edge_from: std.ArrayList(u32) = .empty,
    m_edge_slot: std.ArrayList(u32) = .empty,
    slot_remap: std.ArrayList(u32) = .empty,

    h_csr: CsrBuf = .{},
    m_csr: CsrBuf = .{},
    reach: ReachBuf = .{},

    fn deinit(self: *DagRecorder) void {
        assert(self.raw_edge_u.items.len == self.raw_edge_v.items.len);
        assert(self.h_edge_from.items.len == self.h_edge_to.items.len);
        mem_util.deinit_fields(self, self.gpa);
        self.h_csr.deinit(self.gpa);
        self.m_csr.deinit(self.gpa);
        self.reach.deinit(self.gpa);
    }

    fn record_layer0(self: *DagRecorder, frontier: []const u32) Allocator.Error!void {
        assert(self.layer_offsets.items.len == 0);
        assert(frontier.len > 0);
        if (frontier.len > max_dag_nodes) {
            self.overflowed = true;
            return;
        }
        try self.layer_offsets.append(self.gpa, 0);
        try self.node_eng_id.appendSlice(self.gpa, frontier);
        try self.layer_offsets.append(self.gpa, @intCast(self.node_eng_id.items.len));
    }

    fn begin_layer(self: *DagRecorder, eng: *const Engine) Allocator.Error!void {
        assert(self.layer_offsets.items.len >= 2);
        const prev_len = eng.frontier.items.len;
        assert(prev_len > 0);
        if (prev_len > max_hnodes_per_layer) {
            self.overflowed = true;
            return;
        }
        self.prev_layer_start = self.layer_offsets.items[self.layer_offsets.items.len - 2];
        self.prev_layer_len = @intCast(prev_len);
        self.hnode_count = @intCast(prev_len);
        try self.nid_to_hnode.resize(self.gpa, eng.nodes.items.len);
        @memset(self.nid_to_hnode.items, none_u32);
        for (eng.frontier.items, 0..) |nid, u| {
            self.nid_to_hnode.items[nid] = @intCast(u);
        }
        self.h_edge_from.clearRetainingCapacity();
        self.h_edge_to.clearRetainingCapacity();
        self.m_edge_from.clearRetainingCapacity();
        self.m_edge_slot.clearRetainingCapacity();
        self.slot_remap.clearRetainingCapacity();
    }

    fn ensure_hnode(self: *DagRecorder, nid: u32) Allocator.Error!?u32 {
        assert(!self.overflowed);
        assert(self.hnode_count <= max_hnodes_per_layer);
        if (nid >= self.nid_to_hnode.items.len) {
            const old = self.nid_to_hnode.items.len;
            const want = @as(usize, nid) + 1;
            try self.nid_to_hnode.resize(self.gpa, want);
            @memset(self.nid_to_hnode.items[old..], none_u32);
        }
        if (self.nid_to_hnode.items[nid] != none_u32) return self.nid_to_hnode.items[nid];
        if (self.hnode_count >= max_hnodes_per_layer) {
            self.overflowed = true;
            return null;
        }
        const hid = self.hnode_count;
        self.hnode_count += 1;
        self.nid_to_hnode.items[nid] = hid;
        return hid;
    }

    fn resolve_from_hnode(self: *const DagRecorder, from_nid: u32) ?u32 {
        assert(self.layer_offsets.items.len >= 2);
        assert(self.hnode_count <= max_hnodes_per_layer);
        if (self.overflowed or from_nid >= self.nid_to_hnode.items.len) return null;
        const from_h = self.nid_to_hnode.items[from_nid];
        return if (from_h == none_u32) null else from_h;
    }

    fn append_edge_pair(
        self: *DagRecorder,
        from_list: *std.ArrayList(u32),
        to_list: *std.ArrayList(u32),
        u: u32,
        v: u32,
    ) Allocator.Error!void {
        assert(from_list.items.len == to_list.items.len);
        assert(!self.overflowed);
        if (from_list.items.len >= max_dag_edges) {
            self.overflowed = true;
            return;
        }
        try from_list.append(self.gpa, u);
        try to_list.append(self.gpa, v);
    }

    fn cb_hidden_edge(ctx: *anyopaque, from_nid: u32, to_nid: u32) Allocator.Error!void {
        const self: *DagRecorder = @ptrCast(@alignCast(ctx));
        assert(self.layer_offsets.items.len >= 2);
        assert(self.h_edge_from.items.len == self.h_edge_to.items.len);
        const from_h = self.resolve_from_hnode(from_nid) orelse return;
        const to_h = (try self.ensure_hnode(to_nid)) orelse return;
        try self.append_edge_pair(&self.h_edge_from, &self.h_edge_to, from_h, to_h);
    }

    fn cb_match_slot(ctx: *anyopaque, from_nid: u32, slot_pos: u32) Allocator.Error!void {
        const self: *DagRecorder = @ptrCast(@alignCast(ctx));
        assert(self.layer_offsets.items.len >= 2);
        assert(self.m_edge_from.items.len == self.m_edge_slot.items.len);
        const from_h = self.resolve_from_hnode(from_nid) orelse return;
        try self.append_edge_pair(&self.m_edge_from, &self.m_edge_slot, from_h, slot_pos);
    }

    fn cb_before_filter(ctx: *anyopaque, eng: *const Engine) Allocator.Error!void {
        const self: *DagRecorder = @ptrCast(@alignCast(ctx));
        assert(eng.next.items.len > 0);
        if (self.overflowed) return;
        try self.slot_remap.resize(self.gpa, eng.next.items.len);
        var clean_idx: u32 = 0;
        for (eng.next.items, 0..) |nid, pos| {
            if (!eng.opts.check_invariants or eng.nodes.items[nid].violated_inv == none_u32) {
                self.slot_remap.items[pos] = clean_idx;
                clean_idx += 1;
            } else {
                self.slot_remap.items[pos] = none_u32;
            }
        }
        assert(clean_idx <= eng.next.items.len);
    }

    fn finish_layer(
        self: *DagRecorder,
        max_hidden: u32,
        new_frontier: []const u32,
    ) Allocator.Error!void {
        assert(!self.overflowed);
        assert(new_frontier.len > 0);
        const cur_start: u32 = @intCast(self.node_eng_id.items.len);
        if (cur_start + new_frontier.len > max_dag_nodes) {
            self.overflowed = true;
            return;
        }
        try self.node_eng_id.appendSlice(self.gpa, new_frontier);
        try self.layer_offsets.append(self.gpa, @intCast(self.node_eng_id.items.len));
        try self.layer_edge_offsets.append(self.gpa, @intCast(self.raw_edge_u.items.len));

        try build_local_csr(
            self.gpa,
            self.hnode_count,
            self.m_edge_from.items,
            self.m_edge_slot.items,
            self.slot_remap.items,
            &self.m_csr,
        );
        const use_hidden = max_hidden > 0 and self.h_edge_from.items.len > 0;
        if (use_hidden) {
            try build_local_csr(
                self.gpa,
                self.hnode_count,
                self.h_edge_from.items,
                self.h_edge_to.items,
                null,
                &self.h_csr,
            );
        }
        try self.propagate_layer_edges(
            max_hidden,
            use_hidden,
            cur_start,
            @intCast(new_frontier.len),
        );
    }

    fn propagate_layer_edges(
        self: *DagRecorder,
        max_hidden: u32,
        use_hidden: bool,
        cur_start: u32,
        cur_len: u32,
    ) Allocator.Error!void {
        assert(cur_len > 0);
        assert(self.hnode_count >= self.prev_layer_len);
        try self.reach.any.resize(self.gpa, self.hnode_count);
        try self.reach.cur.resize(self.gpa, self.hnode_count);
        try self.reach.nxt.resize(self.gpa, self.hnode_count);
        try self.reach.v_src.resize(self.gpa, cur_len);
        var chunk_base: u32 = 0;
        while (chunk_base < self.prev_layer_len) : (chunk_base += 64) {
            const chunk_n: u32 = @min(64, self.prev_layer_len - chunk_base);
            @memset(self.reach.any.items, 0);
            @memset(self.reach.cur.items, 0);
            for (0..chunk_n) |b| {
                const mask = @as(u64, 1) << @intCast(b);
                self.reach.any.items[chunk_base + b] = mask;
                self.reach.cur.items[chunk_base + b] = mask;
            }
            if (use_hidden) self.run_hidden_dp(max_hidden);
            if (!try self.emit_chunk_edges(chunk_base, cur_start, cur_len)) return;
        }
    }

    fn run_hidden_dp(self: *DagRecorder, max_hidden: u32) void {
        assert(max_hidden > 0);
        assert(self.h_csr.off.items.len == self.hnode_count + 1);
        var step: u32 = 0;
        while (step < max_hidden) : (step += 1) {
            @memset(self.reach.nxt.items, 0);
            for (0..self.hnode_count) |x| {
                const bits = self.reach.cur.items[x];
                if (bits == 0) continue;
                const hs = self.h_csr.off.items[x];
                const he = self.h_csr.off.items[x + 1];
                for (self.h_csr.dst.items[hs..he]) |y| self.reach.nxt.items[y] |= bits;
            }
            var changed = false;
            for (0..self.hnode_count) |y| {
                const fresh = self.reach.nxt.items[y] & ~self.reach.any.items[y];
                self.reach.any.items[y] |= fresh;
                self.reach.cur.items[y] = fresh;
                if (fresh != 0) changed = true;
            }
            if (!changed) break;
        }
    }

    fn emit_chunk_edges(
        self: *DagRecorder,
        chunk_base: u32,
        cur_start: u32,
        cur_len: u32,
    ) Allocator.Error!bool {
        assert(self.m_csr.off.items.len == self.hnode_count + 1);
        assert(self.reach.v_src.items.len == cur_len);
        @memset(self.reach.v_src.items, 0);
        for (0..self.hnode_count) |x| {
            const bits = self.reach.any.items[x];
            if (bits == 0) continue;
            for (self.m_csr.dst.items[self.m_csr.off.items[x]..self.m_csr.off.items[x + 1]]) |v| {
                self.reach.v_src.items[v] |= bits;
            }
        }
        for (self.reach.v_src.items, 0..) |src_bits, v_local| {
            var bits = src_bits;
            while (bits != 0) {
                const b: u32 = @intCast(@ctz(bits));
                bits &= bits - 1;
                if (self.raw_edge_u.items.len >= max_dag_edges) {
                    self.overflowed = true;
                    return false;
                }
                try self.raw_edge_u.append(self.gpa, self.prev_layer_start + chunk_base + b);
                try self.raw_edge_v.append(self.gpa, cur_start + @as(u32, @intCast(v_local)));
            }
        }
        return true;
    }
};

fn build_local_csr(
    gpa: Allocator,
    n_nodes: u32,
    froms: []const u32,
    tos: []const u32,
    remap_opt: ?[]const u32,
    out: *CsrBuf,
) Allocator.Error!void {
    assert(froms.len == tos.len);
    assert(n_nodes <= max_hnodes_per_layer);
    try out.off.resize(gpa, @as(usize, n_nodes) + 1);
    @memset(out.off.items, 0);
    for (froms, tos) |u, raw_v| {
        const v = if (remap_opt) |rm| rm[raw_v] else raw_v;
        if (v == none_u32) continue;
        out.off.items[@as(usize, u) + 1] += 1;
    }
    var sum: u32 = 0;
    for (out.off.items) |*slot| {
        sum += slot.*;
        slot.* = sum;
    }
    try out.dst.resize(gpa, sum);
    const cursor = try gpa.dupe(u32, out.off.items[0..n_nodes]);
    defer gpa.free(cursor);
    for (froms, tos) |u, raw_v| {
        const v = if (remap_opt) |rm| rm[raw_v] else raw_v;
        if (v == none_u32) continue;
        const pos = cursor[u];
        cursor[u] = pos + 1;
        out.dst.items[pos] = v;
    }
}

fn build_compact_dag(
    gpa: Allocator,
    eng: *Engine,
    rec: *DagRecorder,
    cand_obs: []const u32,
    cand_to_var: []const u32,
) Allocator.Error!?CompactDag {
    assert(rec.layer_offsets.items.len >= 2);
    assert(cand_to_var.len > 0);
    const n_layers = rec.layer_offsets.items.len - 1;
    const raw_n = rec.node_eng_id.items.len;
    const live = try gpa.alloc(bool, raw_n);
    defer gpa.free(live);
    @memset(live, false);
    const last_s = rec.layer_offsets.items[n_layers - 1];
    const last_e = rec.layer_offsets.items[n_layers];
    @memset(live[last_s..last_e], true);

    var ti: usize = n_layers - 1;
    while (ti > 0) {
        ti -= 1;
        const es = rec.layer_edge_offsets.items[ti];
        const ee: usize = if (ti + 1 < rec.layer_edge_offsets.items.len)
            rec.layer_edge_offsets.items[ti + 1]
        else
            rec.raw_edge_u.items.len;
        for (es..ee) |e| {
            if (live[rec.raw_edge_v.items[e]]) live[rec.raw_edge_u.items[e]] = true;
        }
    }
    return finalize_compact_dag(gpa, eng, rec, live, cand_obs, cand_to_var);
}

fn build_compact_csr(
    gpa: Allocator,
    rec: *const DagRecorder,
    remap: []const u32,
    live_n: u32,
) Allocator.Error!struct { off: []u32, dst: []u32 } {
    assert(rec.raw_edge_u.items.len == rec.raw_edge_v.items.len);
    assert(live_n <= max_dag_nodes);
    const edge_off = try gpa.alloc(u32, @as(usize, live_n) + 1);
    errdefer gpa.free(edge_off);
    @memset(edge_off, 0);
    for (rec.raw_edge_u.items, rec.raw_edge_v.items) |u, v| {
        if (remap[u] == none_u32 or remap[v] == none_u32) continue;
        edge_off[@as(usize, remap[u]) + 1] += 1;
    }
    var esum: u32 = 0;
    for (edge_off) |*slot| {
        esum += slot.*;
        slot.* = esum;
    }
    const edge_dst = try gpa.alloc(u32, esum);
    errdefer gpa.free(edge_dst);
    const cursor = try gpa.dupe(u32, edge_off[0..live_n]);
    defer gpa.free(cursor);
    for (rec.raw_edge_u.items, rec.raw_edge_v.items) |u, v| {
        const cu = remap[u];
        const cv = remap[v];
        if (cu == none_u32 or cv == none_u32) continue;
        edge_dst[cursor[cu]] = cv;
        cursor[cu] += 1;
    }
    return .{ .off = edge_off, .dst = edge_dst };
}

fn finalize_compact_dag(
    gpa: Allocator,
    eng: *Engine,
    rec: *const DagRecorder,
    live: []const bool,
    cand_obs: []const u32,
    cand_to_var: []const u32,
) Allocator.Error!?CompactDag {
    const n_layers = rec.layer_offsets.items.len - 1;
    assert(n_layers >= 1);
    assert(live.len == rec.node_eng_id.items.len);
    const remap = try gpa.alloc(u32, live.len);
    defer gpa.free(remap);
    @memset(remap, none_u32);
    const layer_start = try gpa.alloc(u32, n_layers + 1);
    errdefer gpa.free(layer_start);
    var live_n: u32 = 0;
    for (0..n_layers) |t| {
        layer_start[t] = live_n;
        for (rec.layer_offsets.items[t]..rec.layer_offsets.items[t + 1]) |v| {
            if (!live[v]) continue;
            remap[v] = live_n;
            live_n += 1;
        }
    }
    layer_start[n_layers] = live_n;
    const csr = try build_compact_csr(gpa, rec, remap, live_n);
    errdefer {
        gpa.free(csr.dst);
        gpa.free(csr.off);
    }
    const words: u16 = @intCast((cand_to_var.len + 63) / 64);
    const fail_bits = try gpa.alloc(u64, @as(usize, live_n) * words);
    errdefer gpa.free(fail_bits);
    @memset(fail_bits, 0);
    const or_mask = try gpa.alloc(u64, words);
    errdefer gpa.free(or_mask);
    @memset(or_mask, 0);
    if (!try fill_fail_masks(
        gpa,
        eng,
        rec,
        remap,
        cand_obs,
        cand_to_var,
        words,
        fail_bits,
        or_mask,
    )) {
        gpa.free(or_mask);
        gpa.free(fail_bits);
        gpa.free(csr.dst);
        gpa.free(csr.off);
        gpa.free(layer_start);
        return null;
    }
    return .{
        .layer_start = layer_start,
        .edge_off = csr.off,
        .edge_dst = csr.dst,
        .fail_bits = fail_bits,
        .or_mask = or_mask,
        .words = words,
    };
}

const CandObsPair = struct { cj: u32, node: u32 };

fn fill_fail_masks(
    gpa: Allocator,
    eng: *Engine,
    rec: *const DagRecorder,
    remap: []const u32,
    cand_obs: []const u32,
    cand_to_var: []const u32,
    words: u16,
    fail_bits: []u64,
    or_mask: []u64,
) Allocator.Error!bool {
    const n_layers = rec.layer_offsets.items.len - 1;
    const m = cand_to_var.len;
    assert(cand_obs.len == n_layers * m);
    assert(words >= 1);
    var obs_cands: std.ArrayList(CandObsPair) = .empty;
    defer obs_cands.deinit(gpa);
    for (0..n_layers) |t| {
        obs_cands.clearRetainingCapacity();
        for (0..m) |cj| {
            const j = cand_obs[t * m + cj];
            if (j != none_u32) {
                try obs_cands.append(gpa, .{ .cj = @intCast(cj), .node = j });
            }
        }
        if (obs_cands.items.len == 0) continue;
        for (rec.layer_offsets.items[t]..rec.layer_offsets.items[t + 1]) |raw_v| {
            const cv = remap[raw_v];
            if (cv == none_u32) continue;
            const row = eng.row(rec.node_eng_id.items[raw_v]);
            const fbase = @as(usize, cv) * words;
            for (obs_cands.items) |pair| {
                const vi = cand_to_var[pair.cj];
                const ok = eng.matcher.core.matches_inline(
                    pair.node,
                    row[vi],
                    &eng.matcher,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return false,
                };
                if (!ok) {
                    const w = pair.cj >> 6;
                    const bit = @as(u64, 1) << @intCast(pair.cj & 63);
                    fail_bits[fbase + w] |= bit;
                    or_mask[w] |= bit;
                }
            }
        }
    }
    return true;
}
