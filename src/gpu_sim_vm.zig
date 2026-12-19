//! Stack-machine VM that executes `GpuOp` tapes for the GPU simulator (`gpu_sim.zig`).

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const seq_ops = @import("gpu_sim_seq.zig");

const WordVal = gpu_ir.WordVal;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const GpuPopRule = gpu_ir.GpuPopRule;

pub const instruction_limit: u32 = 1 << 20;

const EvalErr = ir.Bail;

const as_int = ir.as_int;
const as_bool = ir.as_bool;
const int_compare = ir.int_compare;
const slice_pool = ir.pool_slice;
const set_member_bit = ir.set_member_bit;

pub const Transition = struct {
    state: WordVal,
    action_id: u32,
    inv_mask: u64 = gpu_ir.all_invariants,
    except_viol_inv: ?u32 = null,
    mult: u64 = 1,
};

const Stack = ir.Stack;

const LoopValues = ir.LoopValues;

pub const VmOutput = struct {
    state: WordVal = gpu_ir.word_zero,
    assigned: WordVal = gpu_ir.word_zero,
    logical: u64 = 0,
    except_key: u64 = gpu_ir.no_except_key,
    except_writes: u8 = 0,
};

pub const LoopFrame = struct {
    loop: ir.Loop,
    values: LoopValues,
    body: u32,
    stack_len: u32,
    stack_floor: u32,
    prev_local: u64,
    prev_had: bool,
    stored: u16 = 0,
    stored_present: u16 = 0,
    at_value: ?u64,
    output: VmOutput,
    emitted_before: u32,
};

pub const GpuVm = struct {
    prog: *const GpuProgram,
    tape: []const GpuOp,
    current: WordVal,
    action_id: ?u32 = null,
    inv_mask: u64 = gpu_ir.all_invariants,
    track_except_layout: ?u16 = null,
    except_inv_mask: u64 = 0,
    output: VmOutput = .{},
    stack: Stack = .{},
    locals: [16]u64 = undefined,
    local_mask: u16 = 0,
    loops: [16]LoopFrame = undefined,
    stored_locals: [16][16]u64 = undefined,
    loop_count: u32 = 0,
    pc: u32 = 0,
    at_value: ?u64 = null,
    emitted: u32 = 0,
    disabled: bool = false,

    pub fn run(self: *GpuVm, ctx: anytype, comptime emit: anytype) EvalErr!void {
        assert(self.tape.len <= std.math.maxInt(u32));
        assert(self.pc <= self.tape.len);
        var rem: u32 = instruction_limit;
        while (self.pc < self.tape.len and !self.disabled) {
            if (rem == 0) return error.Bail;
            rem -= 1;
            const op = self.tape[self.pc];
            self.pc += 1;
            switch (op) {
                .jump => |target| try self.jump(target),
                .jump_if_false, .jump_if_true => |target| {
                    if (try as_bool(try self.stack.pop()) == (op == .jump_if_true)) {
                        try self.jump(target);
                    }
                },
                .loop_int => |l| {
                    const hi = try as_int(try self.stack.pop());
                    const lo = try as_int(try self.stack.pop());
                    try self.begin_loop(l, .{ .ints = .{ .next = lo, .last = hi } });
                },
                .loop_idx => |spec| {
                    const vals = try slice_pool(u64, self.prog.values, spec.values);
                    try self.begin_loop(spec.loop, .{ .indices = vals });
                },
                .loop_set_bit => |spec| {
                    const bits = try self.stack.pop();
                    try self.begin_loop(
                        spec.loop,
                        .{ .set = .{ .bits = bits, .base = spec.base } },
                    );
                },
                .loop_end => try self.end_loop(false),
                .guard_bail_if_false => {
                    if (!try as_bool(try self.stack.pop())) try self.disable_branch();
                },
                .emit_state => try self.emit_state(ctx, emit, 1),
                .emit_state_mult => {
                    const mult = try self.stack.pop();
                    if (mult > 0) try self.emit_state(ctx, emit, mult);
                },
                .host_eval_scalar, .host_write_place => return error.Bail,
                .bail => return error.Bail,
                else => try self.eval_op(op),
            }
        }
        if (!self.disabled and self.loop_count != 0) return error.Bail;
    }

    fn eval_op(self: *GpuVm, op: GpuOp) EvalErr!void {
        const kind = self.prog.word_kind;
        assert(self.stack.len <= self.stack.values.len);
        assert(self.pc > 0);
        switch (op) {
            .push => |v| try self.stack.push(v),
            .drop => _ = try self.stack.pop(),
            .dup => {
                const v = try self.stack.pop();
                try self.stack.push(v);
                try self.stack.push(v);
            },
            .load_local => |s| {
                if ((self.local_mask & (@as(u16, 1) << s)) == 0) return error.Bail;
                try self.stack.push(self.locals[s]);
            },
            .store_local => |s| self.store_local(s, try self.stack.pop()),
            .read_bit => |b| try self.stack.push(try self.read_field(.current, .{
                .offset = b,
                .width = 1,
            })),
            .read_next_bit => |b| try self.stack.push(try self.read_field(.next, .{
                .offset = b,
                .width = 1,
            })),
            .read_field => |r| try self.stack.push(try self.read_field(r.source, r.field)),
            .pop_count => |m| {
                const w = try self.read_word(.current);
                try self.stack.push(gpu_ir.word_popcount(kind, w, m));
            },
            .pop_rule => |r| {
                const w = try self.read_word(.current);
                try self.stack.push(@intFromBool(try eval_pop_rule(self.prog, w, r)));
            },
            .bool_pop_grid => |r| try self.pop_grid(r),
            .eq => {
                const rhs = try self.stack.pop();
                try self.stack.push(@intFromBool((try self.stack.pop()) == rhs));
            },
            .bool_not => try self.stack.push(@intFromBool(!try as_bool(try self.stack.pop()))),
            else => try self.eval_write_or_ext(op),
        }
    }

    fn eval_write_or_ext(self: *GpuVm, op: GpuOp) EvalErr!void {
        assert(self.stack.len <= self.stack.values.len);
        assert(self.pc > 0);
        switch (op) {
            .assign_field => |f| try self.assign_field(f, try self.stack.pop(), false),
            .patch_field => |f| try self.assign_field(f, try self.stack.pop(), true),
            .or_bit, .clear_bit => |b| try self.assign_field(
                .{ .offset = b, .width = 1 },
                @intFromBool(op == .or_bit),
                false,
            ),
            .patch_bit_set, .patch_bit_clear => |b| try self.assign_field(
                .{ .offset = b, .width = 1 },
                @intFromBool(op == .patch_bit_set),
                true,
            ),
            .patch_bit_set_dyn => {
                const b = try self.stack.pop();
                if (b >= self.prog.total_bits) return error.Bail;
                try self.assign_field(.{ .offset = @intCast(b), .width = 1 }, 1, true);
            },
            .unchanged => |m| try self.write_mask(try self.read_word(.current), m, false),
            .copy_unchanged => |c| {
                try self.write_mask(try self.read_word(.current), c.mask, false);
                self.output.logical |= c.logical;
            },
            .mark_assigned => |s| {
                if (!self.can_emit()) return error.Bail;
                self.output.logical |= @as(u64, 1) << s;
            },
            .at => try self.stack.push(self.at_value orelse return error.Bail),
            .save_at => self.at_value = try self.stack.pop(),
            else => try self.eval_ext_op(op),
        }
    }

    fn eval_ext_op(self: *GpuVm, op: GpuOp) EvalErr!void {
        const kind = self.prog.word_kind;
        assert(self.stack.len <= self.stack.values.len);
        assert(self.pc > 0);
        switch (op) {
            .lut_lookup => |r| {
                const idx = try self.stack.pop();
                const vals = try slice_pool(u64, self.prog.values, r);
                if (idx >= vals.len) return error.Bail;
                try self.stack.push(vals[@intCast(idx)]);
            },
            .test_mask_any => |m| {
                const w = try self.read_word(.current);
                const hit = !gpu_ir.word_eql(kind, gpu_ir.word_and(kind, w, m), gpu_ir.word_zero);
                try self.stack.push(@intFromBool(hit));
            },
            .test_mask_all => |m| {
                const w = try self.read_word(.current);
                const hit = gpu_ir.word_eql(kind, gpu_ir.word_and(kind, w, m), m);
                try self.stack.push(@intFromBool(hit));
            },
            .test_mask_none => |m| {
                const w = try self.read_word(.current);
                const hit = gpu_ir.word_eql(kind, gpu_ir.word_and(kind, w, m), gpu_ir.word_zero);
                try self.stack.push(@intFromBool(hit));
            },
            .write_zero_mask => |m| try self.write_mask(gpu_ir.word_zero, m, false),
            .seq_copy => |w| try seq_ops.sequence_copy(self, w),
            else => try self.eval_value_op(op),
        }
    }

    fn eval_value_op(self: *GpuVm, op: GpuOp) EvalErr!void {
        const st = &self.stack;
        assert(st.len <= st.values.len);
        assert(self.pc > 0);
        switch (op) {
            .int_cmp => |cmp| {
                const rhs = try as_int(try st.pop());
                const lhs = try as_int(try st.pop());
                try st.push(@intFromBool(int_compare(cmp, lhs, rhs)));
            },
            .int_add => try ir.arithmetic(st, .add),
            .int_sub => try ir.arithmetic(st, .sub),
            .int_mul => try ir.arithmetic(st, .mul),
            .int_div_floor => try ir.arithmetic(st, .div_floor),
            .int_mod => try ir.arithmetic(st, .mod),
            .int_neg => try ir.arithmetic(st, .neg),
            .int_in_range => |r| {
                const v = try as_int(try st.pop());
                try st.push(@intFromBool(v >= r.lo and v <= r.hi));
            },
            .int_in_bit_mask => |m| {
                const v = try as_int(try st.pop());
                try st.push(@intFromBool((set_member_bit(v, m.base) & m.mask) != 0));
            },
            .int_in_slice => |r| try st.push_int_in(try slice_pool(u64, self.prog.values, r)),
            .set_union => try ir.set_binary(st, .union_bits),
            .set_inter => try ir.set_binary(st, .inter),
            .set_diff => try ir.set_binary(st, .diff),
            .set_subseteq => try ir.set_binary(st, .subseteq),
            .set_card => try st.push(@popCount(try st.pop())),
            .set_bit_test => |dom| try ir.set_element(st, .test_bit, dom),
            .set_add_int => |dom| try ir.set_element(st, .add, dom),
            .set_rem_int => |dom| try ir.set_element(st, .remove, dom),
            .seq_len, .seq_head, .seq_index => |r| try seq_ops.sequence_read(self, op, r),
            .seq_tail, .seq_append => |w| try seq_ops.sequence_write(self, op, w),
            .fcn_index => |r| {
                const f = try self.function_field(r.layout, try st.pop());
                try st.push(try self.read_field(r.source, f));
            },
            .except_update => |layout| {
                const val = try st.pop();
                const key = try st.pop();
                const f = try self.function_field(layout, key);
                try self.assign_field(f, val, true);
                if (self.track_except_layout) |tracked| {
                    if (layout == tracked) {
                        if (self.output.except_writes == 0) {
                            self.output.except_key = key;
                            self.output.except_writes = 1;
                        } else {
                            self.output.except_writes = 2;
                        }
                    }
                }
            },
            else => return error.Bail,
        }
    }

    fn pop_grid(self: *GpuVm, r: ir.Range) EvalErr!void {
        const cells = try slice_pool(gpu_ir.GpuPopGridCell, self.prog.pop_grid_cells, r);
        assert(cells.len == r.len);
        const w = try self.read_word(.current);
        for (cells) |cell| {
            const alive = try eval_pop_rule(self.prog, w, cell.rule);
            const f: ir.Field = .{ .offset = cell.output_bit, .width = 1 };
            try self.assign_field(f, @intFromBool(alive), false);
        }
        assert(self.pc > 0);
    }

    fn read_word(self: *const GpuVm, src: ir.StateSource) EvalErr!WordVal {
        const kind = self.prog.word_kind;
        assert(self.prog.total_bits < gpu_ir.kind_bits(kind));
        assert(!gpu_ir.word_eql(kind, self.current, gpu_ir.word_empty(kind)));
        if (src == .next) return self.output.state;
        if (self.action_id == gpu_ir.no_action) return error.Bail;
        return self.current;
    }

    pub fn field_mask(self: *const GpuVm, field: ir.Field) EvalErr!WordVal {
        const kind = self.prog.word_kind;
        if (field.width > 64 or field.offset > self.prog.total_bits or
            field.width > self.prog.total_bits - field.offset) return error.Bail;
        assert(field.offset <= self.prog.total_bits);
        assert(self.prog.total_bits < gpu_ir.kind_bits(kind));
        return gpu_ir.word_set_field(
            kind,
            gpu_ir.word_zero,
            field.offset,
            field.width,
            ir.mask64(field.width),
        );
    }

    pub fn read_field(self: *const GpuVm, src: ir.StateSource, field: ir.Field) EvalErr!u64 {
        const kind = self.prog.word_kind;
        const mask = try self.field_mask(field);
        if (src == .next and !gpu_ir.word_eql(
            kind,
            gpu_ir.word_and(kind, self.output.assigned, mask),
            mask,
        )) return error.Bail;
        if (src == .next and field.width == 0) {
            if (field.assignment) |slot| {
                if ((self.output.logical & (@as(u64, 1) << slot)) == 0) return error.Bail;
            }
        }
        const st = try self.read_word(src);
        assert(field.width <= 64);
        return field.decode(gpu_ir.word_get_field(kind, st, field.offset, field.width));
    }

    pub fn assign_field(self: *GpuVm, field: ir.Field, v: u64, patch: bool) EvalErr!void {
        const kind = self.prog.word_kind;
        const mask = try self.field_mask(field);
        const raw = try field.encode(v);
        assert(field.width <= 64);
        assert(raw <= ir.mask64(field.width));
        const bits = gpu_ir.word_set_field(kind, gpu_ir.word_zero, field.offset, field.width, raw);
        try self.write_mask(bits, mask, patch);
        if (field.assignment) |slot| self.output.logical |= @as(u64, 1) << slot;
    }

    pub fn write_mask(self: *GpuVm, val: WordVal, mask: WordVal, patch: bool) EvalErr!void {
        const kind = self.prog.word_kind;
        if (!self.can_emit()) return error.Bail;
        if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, mask, self.prog.state_mask), mask)) {
            return error.Bail;
        }
        assert(self.prog.total_bits < gpu_ir.kind_bits(kind));
        const overlap = gpu_ir.word_and(kind, self.output.assigned, mask);
        if (patch) {
            if (!gpu_ir.word_eql(kind, overlap, mask)) return error.Bail;
        } else {
            const exp = gpu_ir.word_and(kind, overlap, val);
            const cur = gpu_ir.word_and(kind, overlap, self.output.state);
            if (!gpu_ir.word_eql(kind, exp, cur)) return error.Bail;
        }
        const keep = gpu_ir.word_and(kind, self.output.state, gpu_ir.word_not(kind, mask));
        self.output.state = gpu_ir.word_or(kind, keep, gpu_ir.word_and(kind, val, mask));
        self.output.assigned = gpu_ir.word_or(kind, self.output.assigned, mask);
    }

    fn function_field(self: *const GpuVm, layout: u32, key: u64) EvalErr!ir.Field {
        if (layout >= self.prog.functions.len) return error.Bail;
        return self.prog.functions[layout].field_at(self.prog.values, key);
    }

    fn jump(self: *GpuVm, target: u32) EvalErr!void {
        if (target < self.pc or target > self.tape.len) return error.Bail;
        assert(self.pc > 0);
        if (self.loop_count > 0 and target >= self.loops[self.loop_count - 1].loop.end) {
            return error.Bail;
        }
        self.pc = target;
        assert(self.pc <= self.tape.len);
    }

    fn store_local(self: *GpuVm, slot: u4, v: u64) void {
        assert(self.loop_count <= self.loops.len);
        const bit = @as(u16, 1) << slot;
        if (self.loop_count > 0) {
            const f = &self.loops[self.loop_count - 1];
            if (slot != f.loop.slot and (f.stored & bit) == 0) {
                f.stored |= bit;
                if ((self.local_mask & bit) != 0) {
                    f.stored_present |= bit;
                    self.stored_locals[self.loop_count - 1][slot] = self.locals[slot];
                }
            }
            assert((f.stored_present & ~f.stored) == 0);
        }
        self.locals[slot] = v;
        self.local_mask |= bit;
    }

    fn restore_stores(self: *GpuVm, f: *LoopFrame) void {
        assert(self.loop_count > 0);
        assert(self.loop_count <= self.loops.len);
        assert((f.stored_present & ~f.stored) == 0);
        self.local_mask &= ~f.stored;
        self.local_mask |= f.stored_present;
        var present = f.stored_present;
        while (present != 0) : (present &= present - 1) {
            const idx = @ctz(present);
            self.locals[idx] = self.stored_locals[self.loop_count - 1][idx];
        }
        f.stored = 0;
        f.stored_present = 0;
    }

    fn begin_loop(self: *GpuVm, loop: ir.Loop, values: LoopValues) EvalErr!void {
        if (loop.end <= self.pc or loop.end > self.tape.len) return error.Bail;
        if (self.tape[loop.end - 1] != .loop_end or self.loop_count == self.loops.len) {
            return error.Bail;
        }
        if (self.loop_count > 0 and loop.end >= self.loops[self.loop_count - 1].loop.end) {
            return error.Bail;
        }
        if (loop.mode == .emit and !self.can_emit()) return error.Bail;
        assert(self.loop_count < self.loops.len);
        var pending = values;
        const first = (try pending.next_value()) orelse {
            self.pc = loop.end;
            if (loop.mode != .emit) try self.stack.push(@intFromBool(loop.mode == .all));
            return;
        };
        const bit = @as(u16, 1) << loop.slot;
        const had = (self.local_mask & bit) != 0;
        const f = &self.loops[self.loop_count];
        f.* = .{
            .loop = loop,
            .values = pending,
            .body = self.pc,
            .stack_len = self.stack.len,
            .stack_floor = self.stack.floor,
            .prev_local = if (had) self.locals[loop.slot] else undefined,
            .prev_had = had,
            .at_value = self.at_value,
            .output = if (loop.mode == .emit) self.output else undefined,
            .emitted_before = self.emitted,
        };
        self.loop_count += 1;
        assert(self.loop_count <= self.loops.len);
        self.stack.floor = self.stack.len;
        self.locals[loop.slot] = first;
        self.local_mask |= bit;
    }

    fn end_loop(self: *GpuVm, disabled: bool) EvalErr!void {
        if (self.loop_count == 0) return error.Bail;
        const f = &self.loops[self.loop_count - 1];
        assert(f.body < f.loop.end);
        if (self.pc != f.loop.end) return error.Bail;
        const pred = switch (f.loop.mode) {
            .all, .any => try as_bool(try self.stack.pop()),
            .emit => false,
        };
        if (!disabled and self.stack.len != f.stack_len) return error.Bail;
        self.stack.len = f.stack_len;
        if (f.stored != 0) self.restore_stores(f);
        self.at_value = f.at_value;
        if (f.loop.mode == .emit) self.output = f.output;

        const existential = f.loop.mode == .any;
        const short = f.loop.mode != .emit and pred == existential;
        if (!short) {
            if (try f.values.next_value()) |v| {
                self.locals[f.loop.slot] = v;
                self.pc = f.body;
                f.emitted_before = self.emitted;
                return;
            }
        }
        self.loop_count -= 1;
        assert(self.loop_count < self.loops.len);
        if (f.prev_had) {
            self.locals[f.loop.slot] = f.prev_local;
        } else {
            self.local_mask &= ~(@as(u16, 1) << f.loop.slot);
        }
        self.stack.floor = f.stack_floor;
        if (f.loop.mode != .emit) {
            try self.stack.push(@intFromBool(if (short) pred else !existential));
        }
    }

    fn disable_branch(self: *GpuVm) EvalErr!void {
        if (!self.can_emit()) return error.Bail;
        assert(self.loop_count <= self.loops.len);
        if (self.loop_count == 0) {
            self.disabled = true;
            return;
        }
        const f = &self.loops[self.loop_count - 1];
        assert(f.loop.mode == .emit);
        self.pc = f.loop.end;
        try self.end_loop(true);
    }

    fn can_emit(self: *const GpuVm) bool {
        assert(self.loop_count <= self.loops.len);
        assert(self.stack.floor <= self.stack.len);
        return self.action_id != null and
            (self.loop_count == 0 or self.loops[self.loop_count - 1].loop.mode == .emit);
    }

    fn emit_state(self: *GpuVm, ctx: anytype, comptime emit: anytype, mult: u64) EvalErr!void {
        const kind = self.prog.word_kind;
        assert(self.prog.total_bits < gpu_ir.kind_bits(kind));
        if (!self.can_emit()) return error.Bail;
        if (!gpu_ir.word_eql(kind, self.output.assigned, self.prog.state_mask)) return error.Bail;
        if ((self.output.logical & self.prog.required_assignments) !=
            self.prog.required_assignments) return error.Bail;
        assert(self.action_id != null);
        var inv_mask = self.inv_mask;
        var except_viol: ?u32 = null;
        if (self.prog.trusted_domains and self.track_except_layout != null and
            self.except_inv_mask != 0 and self.output.except_writes <= 1)
        {
            if (self.output.except_writes == 1) {
                except_viol = try check_except_invs(
                    self.prog,
                    self.output.state,
                    self.track_except_layout.?,
                    self.output.except_key,
                    self.except_inv_mask,
                );
            }
            if (inv_mask == gpu_ir.all_invariants) {
                const n = self.prog.invariants.len;
                inv_mask = if (n >= 64) gpu_ir.all_invariants else ir.mask64(@intCast(n));
            }
            inv_mask &= ~self.except_inv_mask;
        }
        try emit(ctx, Transition{
            .state = self.output.state,
            .action_id = self.action_id.?,
            .inv_mask = inv_mask,
            .except_viol_inv = except_viol,
            .mult = mult,
        });
        assert(self.emitted < instruction_limit);
        self.emitted += 1;
    }
};

pub fn eval_pop_rule(prog: *const GpuProgram, w: WordVal, rule: GpuPopRule) EvalErr!bool {
    const kind = prog.word_kind;
    if (rule.self_bit >= prog.total_bits) return error.Bail;
    const n = gpu_ir.word_popcount(kind, w, rule.nbr_mask);
    assert(n <= gpu_ir.kind_bits(kind));
    if (n >= 64) return error.Bail;
    assert(rule.self_bit < gpu_ir.kind_bits(kind));
    const lut = if (gpu_ir.word_test_bit(kind, w, rule.self_bit)) rule.alive_lut else rule.dead_lut;
    return (lut & (@as(u64, 1) << @intCast(n))) != 0;
}

pub fn reject_emit(_: void, _: Transition) EvalErr!void {
    unreachable;
}

fn check_except_invs(
    prog: *const GpuProgram,
    state: WordVal,
    layout: u16,
    key: u64,
    mask: u64,
) EvalErr!?u32 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(mask != 0);
    for (prog.except_invs) |ei| {
        if (ei.fcn_layout != layout or (ei.inv_mask & mask) == 0) continue;
        const in_dom = if (ei.key_range) |kr| blk: {
            const k = try as_int(key);
            break :blk k >= kr.lo and k <= kr.hi;
        } else blk: {
            const keys = try slice_pool(u64, prog.values, ei.domain_keys);
            break :blk std.mem.indexOfScalar(u64, keys, key) != null;
        };
        if (!in_dom) continue;
        var vm: GpuVm = .{
            .prog = prog,
            .tape = try slice_pool(GpuOp, prog.ops, ei.body_ops),
            .current = state,
        };
        vm.locals[0] = key;
        vm.local_mask = 1;
        try vm.run({}, reject_emit);
        if (vm.stack.len != 1) return error.Bail;
        if (!try as_bool(try vm.stack.pop())) {
            return @intCast(@ctz(ei.inv_mask & mask));
        }
    }
    return null;
}
