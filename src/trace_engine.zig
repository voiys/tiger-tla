//! Stepping engine state for trace validation; methods live in `trace_*` siblings.

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const json_doc = @import("json_doc.zig");
const mem_util = @import("mem_util.zig");
const trace_diverge = @import("trace_diverge.zig");
const trace_ingest = @import("trace_ingest.zig");
const trace_match = @import("trace_match.zig");
const trace_matcher = @import("trace_matcher.zig");
const trace_step = @import("trace_step.zig");
const trace_types = @import("trace_types.zig");
const value = @import("value.zig");
const trace_finish = @import("trace_finish.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const JsonDoc = json_doc.JsonDoc;
const TraceOptions = trace_types.TraceOptions;
const Observation = trace_types.Observation;
const StepNode = trace_types.StepNode;
const ParamBinding = trace_types.ParamBinding;
const Slot = trace_types.Slot;
const Matcher = trace_matcher.Matcher;

pub const Engine = struct {
    gpa: Allocator,
    env: *ModelEnv,
    doc: *JsonDoc,
    opts: TraceOptions,
    n: u32,
    obs: std.ArrayList(Observation) = .empty,
    obs_vals: std.ArrayList(u32) = .empty,
    field_seen: std.ArrayList(bool) = .empty,
    field_omitted: std.ArrayList(bool) = .empty,
    rows: std.ArrayList(ValueId) = .empty,
    nodes: std.ArrayList(StepNode) = .empty,
    frontier: std.ArrayList(u32) = .empty,
    next: std.ArrayList(u32) = .empty,
    matched: std.AutoHashMapUnmanaged(u64, Slot) = .empty,
    layer_a: std.ArrayList(u32) = .empty,
    layer_b: std.ArrayList(u32) = .empty,
    visited: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    cur: std.ArrayList(ValueId) = .empty,
    succ_rows: std.ArrayList(ValueId) = .empty,
    succ_acts: std.ArrayList(u32) = .empty,
    params_buf: std.ArrayList(ParamBinding) = .empty,
    matcher: Matcher,

    pub fn init(gpa: Allocator, env: *ModelEnv, doc: *JsonDoc, opts: TraceOptions) Engine {
        assert(env.frozen);
        assert(opts.state_limit >= 1);
        return .{
            .gpa = gpa,
            .env = env,
            .doc = doc,
            .opts = opts,
            .n = env.var_count(),
            .matcher = Matcher.init(gpa, doc, &env.pool),
        };
    }

    pub fn deinit(self: *Engine) void {
        assert(self.rows.items.len == self.nodes.items.len * self.n);
        assert(self.obs_vals.items.len == self.obs.items.len * self.n);
        mem_util.deinit_fields(self, self.gpa);
        self.matcher.deinit();
    }

    pub fn reset_retaining_capacity(self: *Engine) void {
        assert(self.field_seen.items.len == self.n);
        assert(self.rows.items.len == self.nodes.items.len * self.n);
        self.obs.clearRetainingCapacity();
        self.obs_vals.clearRetainingCapacity();
        @memset(self.field_seen.items, false);
        @memset(self.field_omitted.items, false);
        self.rows.clearRetainingCapacity();
        self.nodes.clearRetainingCapacity();
        self.frontier.clearRetainingCapacity();
        self.next.clearRetainingCapacity();
        self.matched.clearRetainingCapacity();
        self.layer_a.clearRetainingCapacity();
        self.layer_b.clearRetainingCapacity();
        self.visited.clearRetainingCapacity();
        self.cur.clearRetainingCapacity();
        self.succ_rows.clearRetainingCapacity();
        self.succ_acts.clearRetainingCapacity();
        self.params_buf.clearRetainingCapacity();
    }

    pub fn row(self: *const Engine, id: u32) []const ValueId {
        assert(id < self.nodes.items.len);
        const start = @as(usize, id) * self.n;
        assert(start + self.n <= self.rows.items.len);
        return self.rows.items[start .. start + self.n];
    }

    pub fn obs_val(self: *const Engine, oi: usize, var_idx: usize) u32 {
        assert(oi < self.obs.items.len);
        assert(var_idx < self.n);
        return self.obs_vals.items[self.obs.items[oi].vals + var_idx];
    }

    pub inline fn is_cancelled(self: *const Engine) bool {
        assert(self.env.frozen);
        assert(self.opts.state_limit >= 1);
        const flag = self.opts.cancel_flag orelse return false;
        return flag.load(.acquire);
    }

    // ---- from trace_ingest.zig
    pub const run = trace_ingest.run;
    pub const make_cancelled = trace_ingest.make_cancelled;
    pub const check_assumes = trace_ingest.check_assumes;
    pub const parse_all_lines = trace_ingest.parse_all_lines;
    pub const var_named = trace_ingest.var_named;
    pub const ingest_obs = trace_ingest.ingest_obs;
    pub const extract_envelope = trace_ingest.extract_envelope;
    pub const extract_state_fields = trace_ingest.extract_state_fields;
    pub const parse_err_at = trace_ingest.parse_err_at;
    // ---- from trace_match.zig
    pub const row_fp = trace_match.row_fp;
    pub const same_row = trace_match.same_row;
    pub const find_matched_key = trace_match.find_matched_key;
    pub const find_visited_key = trace_match.find_visited_key;
    pub const add_node = trace_match.add_node;
    pub const in_model = trace_match.in_model;
    pub const first_violated_inv = trace_match.first_violated_inv;
    pub const obs_match = trace_match.obs_match;
    pub const action_matches_hint = trace_match.action_matches_hint;
    pub const action_args_match = trace_match.action_args_match;
    pub const collect_action_params = trace_match.collect_action_params;
    pub const root_def_id = trace_match.root_def_id;
    pub const eval_cell_binding = trace_match.eval_cell_binding;
    pub const eval_cell_val = trace_match.eval_cell_val;
    pub const has_param_id = trace_match.has_param_id;
    pub const find_param = trace_match.find_param;
    // ---- from trace_step.zig
    pub const load_initial = trace_step.load_initial;
    pub const ingest_initial = trace_step.ingest_initial;
    pub const step_obs = trace_step.step_obs;
    pub const match_initial_states = trace_step.match_initial_states;
    pub const check_slot_admission = trace_step.check_slot_admission;
    pub const store_matched_slot = trace_step.store_matched_slot;
    pub const state_limit_error = trace_step.state_limit_error;
    pub const eval_succs_from = trace_step.eval_succs_from;
    pub const record_direct_initial_match = trace_step.record_direct_initial_match;
    pub const match_direct_step = trace_step.match_direct_step;
    pub const try_stutter_match = trace_step.try_stutter_match;
    pub const expand_match_from = trace_step.expand_match_from;
    pub const record_matched_successor = trace_step.record_matched_successor;
    pub const bridge_hidden_steps = trace_step.bridge_hidden_steps;
    pub const expand_hidden_layer = trace_step.expand_hidden_layer;
    pub const push_hidden_state = trace_step.push_hidden_state;
    pub const filter_invariants = trace_step.filter_invariants;
    // ---- from trace_diverge.zig
    pub const build_divergence = trace_diverge.build_divergence;
    pub const collect_divergence_candidates = trace_diverge.collect_divergence_candidates;
    pub const scan_divergence_from = trace_diverge.scan_divergence_from;
    pub const count_mismatches = trace_diverge.count_mismatches;
    pub const build_var_diffs = trace_diverge.build_var_diffs;
    pub const format_divergence_msg = trace_diverge.format_divergence_msg;
    // ---- from trace_finish.zig
    pub const finish_ok = trace_finish.finish_ok;
    pub const apply_coverage_gates = trace_finish.apply_coverage_gates;
    pub const populate_coverage = trace_finish.populate_coverage;
    pub const populate_field_coverage = trace_finish.populate_field_coverage;
    pub const pick_best_node = trace_finish.pick_best_node;
    pub const format_witness_prefix = trace_finish.format_witness_prefix;
    pub const write_prefix_state = trace_finish.write_prefix_state;
    pub const eval_error = trace_finish.eval_error;
};
