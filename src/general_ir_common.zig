//! Shared General-IR limits and small compile/fold helpers.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ModelEnv = eval.ModelEnv;
const ir_match = @import("general_ir_match.zig");
const RecSetExtrema = ir_match.RecSetExtrema(Op);
const RecSetFold = ir_match.RecSetFold;
const RecDefSetFold = ir_match.RecDefSetFold;
const ir_types = @import("general_ir_types.zig");
const Op = ir_types.Op;

pub const max_code_per_unit: usize = 16384;
pub const max_compile_tasks: usize = 512;
pub const max_inline_depth: u8 = 32;
pub const max_unit_locals: usize = 192;
pub const max_vm_locals: usize = 1024;
pub const max_vm_calls: usize = 128;
pub const max_rec_defs: usize = 256;
pub const rec_memo_size: usize = 32768;
pub const rec_memo_mask: usize = rec_memo_size - 1;
pub const rec_memo_arena_cap: u32 = 262_144;
pub const inv_memo_size: usize = 16384;
pub const inv_memo_mask: usize = inv_memo_size - 1;
pub const inv_memo_sites: usize = 128;
pub const imp_memo_size: usize = 32768;
pub const imp_memo_mask: usize = imp_memo_size - 1;
pub const imp_memo_sites: usize = 32;
pub const max_ps_filters: usize = 64;
pub const max_vm_cps: usize = 64;
pub const max_inst_cache: u16 = 16;
pub const max_env_thunks: u16 = 32;
pub const const_fold_budget: u64 = 4096;

/// `false` for an evaluation failure; `error.OutOfMemory` is forwarded, never swallowed.
pub fn false_unless_oom(err: value.Error) error{OutOfMemory}!bool {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.EvalFailed => false,
    };
}

/// `null` for an evaluation failure; `error.OutOfMemory` is forwarded, never swallowed.
pub fn null_unless_oom(T: type, err: value.Error) error{OutOfMemory}!?T {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.EvalFailed => null,
    };
}

/// `resolve_ref` where an evaluation failure is `null`; `error.OutOfMemory` is forwarded.
pub fn resolve_ref_soft(
    env: *ModelEnv,
    name: StrId,
    alias: StrId,
    scope_env: u32,
    args: []const NodeId,
) error{OutOfMemory}!?ModelEnv.Res {
    assert(name != intern.invalid_id);
    assert(scope_env < env.cells.items.len);
    return env.resolve_ref(name, alias, scope_env, args) catch |err| {
        return null_unless_oom(ModelEnv.Res, err);
    };
}

/// Frees every non-empty slice field of `*self`; the struct owns all of its slices.
pub fn free_slice_fields(self: anytype, gpa: std.mem.Allocator) void {
    comptime assert(@typeInfo(@TypeOf(self)) == .pointer);
    const info = @typeInfo(@typeInfo(@TypeOf(self)).pointer.child).@"struct";
    comptime assert(info.field_names.len > 0);
    inline for (info.field_names, info.field_types) |name, F| {
        if (comptime @typeInfo(F) == .pointer and @typeInfo(F).pointer.size == .slice) {
            if (@field(self, name).len > 0) gpa.free(@field(self, name));
        }
    }
}

pub fn fold_ast_bin_op(kind: ast.OpKind) ?Op {
    return ir_match.fold_ast_bin_op(Op, kind);
}

pub fn fold_bin_op_name(env: *const ModelEnv, name: StrId) ?Op {
    return ir_match.fold_bin_op_name(Op, env, name);
}

pub fn fold_bin_op(env: *const ModelEnv, op_node: NodeId) ?Op {
    return ir_match.fold_bin_op(Op, env, op_node);
}

pub fn is_vm_fold_builtin(env: *const ModelEnv, info: stdlib.Info, args: []const NodeId) bool {
    return ir_match.is_vm_fold_builtin(Op, env, info, args);
}

pub fn match_rec_set_extrema(
    env: *const ModelEnv,
    defs_r: ast.RangeSlice,
    body: NodeId,
) ?RecSetExtrema {
    return ir_match.match_rec_set_extrema(Op, env, defs_r, body);
}

pub fn match_rec_set_fold(env: *const ModelEnv, defs_r: ast.RangeSlice, body: NodeId) ?RecSetFold {
    return ir_match.match_rec_set_fold(Op, env, defs_r, body);
}

pub fn match_rec_def_set_fold(env: *const ModelEnv, d: DefId) ?RecDefSetFold {
    return ir_match.match_rec_def_set_fold(Op, env, d);
}
