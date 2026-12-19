//! Evaluation helpers shared by the serial checker and parallel workers.
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");

const value = @import("value.zig");

const gb_checker = @import("general_bfs_checker.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const Checker = gb_checker.Checker;
const Failure = gb_sym_util.Failure;

const gb_seval_packed = @import("general_bfs_seval_packed.zig");
const gb_seval_unpacked = @import("general_bfs_seval_unpacked.zig");

/// Evaluation, action-expansion and symmetry-permutation methods whose bodies are identical for
/// the serial `Checker` and the parallel `GeneralWorker`; each struct re-exports them as methods.
pub const SharedEval = struct {
    pub const PackedExpCtx = struct {
        ck: *const Checker,
        cm: *const general_ir.CompiledModel,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        stutter_out: *u32,
        /// master only: interpreted actions stream successors into this context
        stream: ?*PackedStreamCtx = null,
        /// master batch path only: an action that would stream defers the state instead
        defer_stream: bool = false,
    };

    /// `Checker.expand_packed`'s state while interpreted actions stream successors. Batched
    /// successors found before a streamed one (`acts[committed..]`, packed up to
    /// `fb_packed` rows of the current interpreted action) are checked first, so ordinals
    /// match a non-streaming replay of the state.
    pub const PackedStreamCtx = struct {
        ck: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        interner: packed_row.LeafInterner,
        fresh: u32 = 0,
        emitted: u64 = 0,
        committed: usize = 0,
        fb_acts_before: usize = 0,
        fb_packed: usize = 0,
        fail: ?Failure = null,
        shape_mismatch: bool = false,
    };

    pub const perm_maps = gb_seval_unpacked.perm_maps;
    pub const flat_perm_list = gb_seval_unpacked.flat_perm_list;
    pub const inc_eval_allowed = gb_seval_unpacked.inc_eval_allowed;
    pub const eval_view = gb_seval_unpacked.eval_view;
    pub const eval_compiled_pred = gb_seval_unpacked.eval_compiled_pred;
    pub const eval_pred_unpacked_inc = gb_seval_unpacked.eval_pred_unpacked_inc;
    pub const all_hold_compiled = gb_seval_unpacked.all_hold_compiled;
    pub const expand_action_into = gb_seval_unpacked.expand_action_into;
    pub const expand_one_action = gb_seval_unpacked.expand_one_action;
    pub const fingerprint_full_with = gb_seval_unpacked.fingerprint_full_with;
    pub const fingerprint_succ_with = gb_seval_unpacked.fingerprint_succ_with;
    pub const expand_actions = gb_seval_unpacked.expand_actions;
    pub const expand_action_into_stream = gb_seval_unpacked.expand_action_into_stream;
    pub const permuted = gb_seval_unpacked.permuted;
    pub const permuted_model_slow = gb_seval_unpacked.permuted_model_slow;
    pub const permute = gb_seval_unpacked.permute;
    pub const perm_idx_lookup = gb_seval_unpacked.perm_idx_lookup;
    pub const permute_push_kids = gb_seval_unpacked.permute_push_kids;
    pub const permute_build_with = gb_seval_unpacked.permute_build_with;
    pub const permute_push_children = gb_seval_unpacked.permute_push_children;
    pub const permute_build = gb_seval_unpacked.permute_build;
    pub const permute_build_fcn = gb_seval_unpacked.permute_build_fcn;
    pub const try_perm_lazy = gb_seval_unpacked.try_perm_lazy;
    pub const canonical = gb_seval_unpacked.canonical;
    pub const canonical_order = gb_seval_unpacked.canonical_order;
    pub const first_false_compiled_idx = gb_seval_unpacked.first_false_compiled_idx;
    pub const eval_pred_packed_with = gb_seval_packed.eval_pred_packed_with;
    pub const first_false_packed_idx = gb_seval_packed.first_false_packed_idx;
    pub const compute_packed_delta_key = gb_seval_packed.compute_packed_delta_key;
    pub const packed_exp_res = gb_seval_packed.packed_exp_res;
    pub const packed_exp_err = gb_seval_packed.packed_exp_err;
    pub const packed_exp_ok = gb_seval_packed.packed_exp_ok;
    pub const packed_exp_mismatch = gb_seval_packed.packed_exp_mismatch;
    pub const record_packed_mismatch = gb_seval_packed.record_packed_mismatch;
    pub const run_actions_packed_loop = gb_seval_packed.run_actions_packed_loop;
    pub const expand_actions_packed_core = gb_seval_packed.expand_actions_packed_core;
    pub const run_native_action_batch_core = gb_seval_packed.run_native_action_batch_core;
    pub const run_one_action_packed_core = gb_seval_packed.run_one_action_packed_core;
    pub const expand_action_packed_fb_core = gb_seval_packed.expand_action_packed_fb_core;
    pub const pack_fb_rows_core = gb_seval_packed.pack_fb_rows_core;
    pub const pack_fb_rows_from_core = gb_seval_packed.pack_fb_rows_from_core;
    pub const pack_row_core = gb_seval_packed.pack_row_core;
    pub const eval_pred_packed_inc_fast = gb_seval_packed.eval_pred_packed_inc_fast;
    pub const eval_packed_compiled = gb_seval_packed.eval_packed_compiled;
};
