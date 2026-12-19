//! Sequence read/write/copy ops and sequence delta-rule updates for the GPU simulator.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const vm_mod = @import("gpu_sim_vm.zig");

const WordVal = gpu_ir.WordVal;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const GpuVm = vm_mod.GpuVm;

const EvalErr = ir.Bail;

const as_int = ir.as_int;

fn seq_len_val(self: *const GpuVm, seq: *const ir.Sequence, src: ir.StateSource) EvalErr!u32 {
    assert(seq.len.width <= 64);
    const len = try self.read_field(src, seq.len);
    if (len > seq.capacity) return error.Bail;
    assert(len <= seq.capacity);
    return @intCast(len);
}

pub fn sequence_read(self: *GpuVm, op: GpuOp, read: ir.SequenceRead) EvalErr!void {
    if (read.layout >= self.prog.sequences.len) return error.Bail;
    assert(read.layout < self.prog.sequences.len);
    const seq = &self.prog.sequences[read.layout];
    const len = try seq_len_val(self, seq, read.source);
    if (op == .seq_len) return self.stack.push(len);
    const idx = if (op == .seq_index) try as_int(try self.stack.pop()) else 1;
    if (idx < 1 or idx > len) return error.Bail;
    assert(idx > 0);
    const f = try seq.element(@intCast(idx - 1));
    try self.stack.push(try self.read_field(read.source, f));
}

pub fn sequence_copy(self: *GpuVm, write: ir.SequenceWrite) EvalErr!void {
    if (write.to >= self.prog.sequences.len or write.from.layout >= self.prog.sequences.len) {
        return error.Bail;
    }
    const src = &self.prog.sequences[write.from.layout];
    const dst = &self.prog.sequences[write.to];
    const len = try seq_len_val(self, src, write.from.source);
    if (len > dst.capacity) return error.Bail;
    assert(len <= dst.capacity);
    try self.assign_field(dst.len, len, write.patch);
    for (0..dst.capacity) |i| {
        const df = try dst.element(@intCast(i));
        if (i < len) {
            const sf = try src.element(@intCast(i));
            try self.assign_field(df, try self.read_field(write.from.source, sf), write.patch);
        } else {
            const m = try self.field_mask(df);
            try self.write_mask(gpu_ir.word_zero, m, write.patch);
        }
    }
}

pub fn sequence_write(self: *GpuVm, op: GpuOp, write: ir.SequenceWrite) EvalErr!void {
    if (write.to >= self.prog.sequences.len or write.from.layout >= self.prog.sequences.len) {
        return error.Bail;
    }
    const src = &self.prog.sequences[write.from.layout];
    const dst = &self.prog.sequences[write.to];
    const len = try seq_len_val(self, src, write.from.source);
    const is_append = op == .seq_append;
    if (!is_append and len == 0) return error.Bail;
    const next_len = if (is_append) len + 1 else len - 1;
    if (next_len > dst.capacity) return error.Bail;
    assert(next_len <= dst.capacity);
    const appended = if (is_append) try self.stack.pop() else 0;
    var vals: [64]u64 = undefined;
    if (next_len > vals.len) return error.Bail;
    if (is_append) {
        for (0..len) |i| {
            const sf = try src.element(@intCast(i));
            vals[i] = try self.read_field(write.from.source, sf);
        }
        vals[len] = appended;
    } else {
        for (0..next_len) |i| {
            const sf = try src.element(@intCast(i + 1));
            vals[i] = try self.read_field(write.from.source, sf);
        }
    }
    try self.assign_field(dst.len, next_len, write.patch);
    for (0..dst.capacity) |i| {
        const df = try dst.element(@intCast(i));
        if (i < next_len) {
            try self.assign_field(df, vals[i], write.patch);
        } else {
            const m = try self.field_mask(df);
            try self.write_mask(gpu_ir.word_zero, m, write.patch);
        }
    }
}

fn eval_delta_seq_append(
    prog: *const GpuProgram,
    state: WordVal,
    src: *const ir.Sequence,
    dst: *const ir.Sequence,
    su: ir.SequenceUpdate,
    len: u32,
    next_in: WordVal,
) EvalErr!WordVal {
    const kind = prog.word_kind;
    assert(len <= src.capacity);
    assert(dst.len.width <= 64);
    const nlen = len + 1;
    if (nlen > dst.capacity) return error.Bail;
    const logical: u64 = switch (su.operation) {
        .append_constant => |c| c,
        .append_head => |hs_layout| blk: {
            const hs = &prog.sequences[hs_layout];
            const hlen = gpu_ir.word_get_field(kind, state, hs.len.offset, hs.len.width);
            if (hlen == 0) return error.Bail;
            const hf = try hs.element(0);
            break :blk try hf.decode(
                gpu_ir.word_get_field(kind, state, hf.offset, hf.width),
            );
        },
        .tail => unreachable,
    };
    const elem_raw = try dst.first.encode(logical);
    assert(elem_raw <= ir.mask64(dst.first.width));
    const src_word = if (su.write.from.source == .next) next_in else state;
    var next = gpu_ir.word_set_field(kind, next_in, dst.len.offset, dst.len.width, nlen);
    for (0..dst.capacity) |i| {
        const df = try dst.element(@intCast(i));
        const raw = if (i < len) blk: {
            const sf = try src.element(@intCast(i));
            break :blk gpu_ir.word_get_field(kind, src_word, sf.offset, sf.width);
        } else if (i == len) elem_raw else 0;
        next = gpu_ir.word_set_field(kind, next, df.offset, df.width, raw);
    }
    return next;
}

pub fn apply_seq_update(
    prog: *const GpuProgram,
    state: WordVal,
    next_in: WordVal,
    su: ir.SequenceUpdate,
) EvalErr!WordVal {
    const kind = prog.word_kind;
    assert(su.write.from.layout < prog.sequences.len);
    assert(su.write.to < prog.sequences.len);
    const src = &prog.sequences[su.write.from.layout];
    const dst = &prog.sequences[su.write.to];
    const src_word = if (su.write.from.source == .next) next_in else state;
    const len_raw = gpu_ir.word_get_field(kind, src_word, src.len.offset, src.len.width);
    const len: u32 = @intCast(len_raw);
    if (len > src.capacity) return error.Bail;
    if (su.operation != .tail) {
        return eval_delta_seq_append(prog, state, src, dst, su, len, next_in);
    }
    if (len == 0 or len - 1 > dst.capacity) return error.Bail;
    const nlen = len - 1;
    var next = gpu_ir.word_set_field(kind, next_in, dst.len.offset, dst.len.width, nlen);
    for (0..dst.capacity) |i| {
        const df = try dst.element(@intCast(i));
        const raw = if (i < nlen) blk: {
            const sf = try src.element(@intCast(i + 1));
            break :blk gpu_ir.word_get_field(kind, src_word, sf.offset, sf.width);
        } else 0;
        next = gpu_ir.word_set_field(kind, next, df.offset, df.width, raw);
    }
    return next;
}
