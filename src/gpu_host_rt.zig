//! Per-worker lock-free memoized host-region runtime for mixed-mode AOT and JIT execution.
//!
//! When `gpu_lower` encounters an isolated pure subexpression that cannot be lowered to flat
//! bit-packed IR (e.g., `RECURSIVE Linearize`, `OrderSet`, `CHOOSE`, or `FoldSet`), it emits
//! `GpuOp.host_write_place` or `GpuOp.host_eval_scalar`. At runtime, each worker looks up
//! `(memo_group, cur_state & read_word_mask)` in its private open-addressing memo table; on a
//! miss it decodes only `read_vars_mask`, evaluates in its thread-local `eval.ModelEnv` clone,
//! packs the result into the target domain (bailing on overflow), caches it, and returns.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const value = @import("value.zig");
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const general_ir = @import("general_ir.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;
const WordVal = gpu_ir.WordVal;
const HostDom = gpu_ir.HostDom;
const HostRegion = gpu_ir.HostRegion;

const memo_init_slots: usize = 256;
const memo_max_slots: usize = 1 << 17;
const memo_probe: usize = 16;
const scratch_reset_cap: u32 = 65536;
const var_cache_slots: usize = 64;
const var_cache_mask: usize = var_cache_slots - 1;

const SubsetItem = struct {
    bit: u16,
    id: Id,
};

const SubsetMeta = struct {
    items: []SubsetItem = &.{},
    sorted: bool = false,
    identity: bool = false,
};

const VarCacheEntry = struct {
    epoch: u64 = 0,
    vi: u8 = 0,
    bits: u64 = 0,
    val: Id = none,
};

const MemoEntry = struct {
    tag: u64 = 0,
    group: u16 = 0,
    _pad: [3]u16 = .{ 0, 0, 0 },
    key: [8]u64 = .{0} ** 8,
    val: [8]u64 = .{0} ** 8,
};

const HostWorker = struct {
    _align: [0]u8 align(64) = .{},
    env: eval.ModelEnv = undefined,
    vm: general_ir.VmExec = .{},
    var_cache: [var_cache_slots]VarCacheEntry = [_]VarCacheEntry{.{}} ** var_cache_slots,
    var_cache_epoch: u64 = 1,
    memo: []MemoEntry = &.{},
    memo_used: usize = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    inited: bool = false,
};

pub const HostRuntime = struct {
    gpa: Allocator,
    prog: *const gpu_ir.GpuProgram,
    vm_model: general_ir.CompiledModel = .empty,
    group_entries: []u32 = &.{},
    subset_meta: []SubsetMeta = &.{},
    lanes: u8,
    workers: []align(64) HostWorker,

    pub fn init(
        gpa: Allocator,
        master: *eval.ModelEnv,
        prog: *const gpu_ir.GpuProgram,
        n_workers: u32,
    ) Allocator.Error!HostRuntime {
        assert(master.frozen);
        assert(n_workers >= 1 and n_workers <= 256);
        assert(prog.host_regions.len > 0);
        var built = try compile_regions_vm(gpa, master, prog.host_regions);
        errdefer {
            built.model.deinit(gpa);
            gpa.free(built.group_entries);
        }
        const smeta = try build_subset_meta(gpa, &master.pool, prog.host_doms);
        errdefer free_subset_meta(gpa, smeta);
        const ws = try gpa.alignedAlloc(HostWorker, .@"64", n_workers);
        errdefer gpa.free(ws);
        for (ws) |*w| w.* = .{};
        errdefer {
            for (ws) |*w| {
                if (w.memo.len > 0) gpa.free(w.memo);
                w.vm.deinit(gpa);
                if (w.inited) w.env.deinit_worker();
            }
        }
        for (ws) |*w| {
            try eval.ModelEnv.init_worker(&w.env, gpa, master);
            w.inited = true;
        }
        return .{
            .gpa = gpa,
            .prog = prog,
            .vm_model = built.model,
            .group_entries = built.group_entries,
            .subset_meta = smeta,
            .lanes = gpu_ir.kind_lanes(prog.word_kind),
            .workers = ws,
        };
    }

    pub fn deinit(self: *HostRuntime) void {
        assert(self.workers.len >= 1);
        assert(self.lanes >= 1 and self.lanes <= 8);
        for (self.workers) |*w| {
            if (w.memo.len > 0) self.gpa.free(w.memo);
            w.vm.deinit(self.gpa);
            if (w.inited) w.env.deinit_worker();
        }
        self.gpa.free(self.workers);
        free_subset_meta(self.gpa, self.subset_meta);
        if (self.group_entries.len > 0) self.gpa.free(self.group_entries);
        self.vm_model.deinit(self.gpa);
        self.* = undefined;
    }
    const BuiltVm = struct {
        model: general_ir.CompiledModel,
        group_entries: []u32,
    };

    fn compile_regions_vm(
        gpa: Allocator,
        master: *eval.ModelEnv,
        regions: []const HostRegion,
    ) Allocator.Error!BuiltVm {
        assert(master.frozen);
        assert(regions.len > 0);
        var max_g: usize = 0;
        for (regions) |reg| {
            if (@as(usize, reg.memo_group) + 1 > max_g) max_g = @as(usize, reg.memo_group) + 1;
        }
        const saved_frozen = master.cells_frozen;
        master.cells.shrinkRetainingCapacity(saved_frozen);
        defer {
            master.cells_frozen = saved_frozen;
            master.cells.shrinkRetainingCapacity(saved_frozen);
        }
        const preds = try gpa.alloc(eval.Pred, max_g);
        defer gpa.free(preds);
        const allow_nxt = try gpa.alloc(bool, max_g);
        defer gpa.free(allow_nxt);
        const seen = try gpa.alloc(bool, max_g);
        defer gpa.free(seen);
        @memset(seen, false);
        for (regions) |reg| {
            const g: usize = reg.memo_group;
            if (seen[g]) continue;
            seen[g] = true;
            var bind_env = reg.base_env;
            for (reg.bindings) |b| {
                const cid: u32 = @intCast(master.cells.items.len);
                try master.cells.append(master.gpa, .{
                    .kind = .val,
                    .name = b.name,
                    .next = bind_env,
                    .scope = master.cells.items[bind_env].scope,
                    .a = b.val,
                    .b = 0,
                });
                bind_env = cid;
            }
            preds[g] = .{ .name = none, .node = reg.node, .env = bind_env };
            allow_nxt[g] = reg.reads_primed;
        }
        master.cells_frozen = @intCast(master.cells.items.len);
        var model = try general_ir.CompiledModel.build_host_exprs(gpa, master, preds, allow_nxt);
        errdefer model.deinit(gpa);
        try model.ensure_jit(gpa, &master.pool);
        const entries = try gpa.alloc(u32, max_g);
        for (model.invariants, entries) |inv, *dst| dst.* = inv.entry;
        return .{ .model = model, .group_entries = entries };
    }

    pub fn eval_c(
        host_ctx: ?*anyopaque,
        worker_id: u32,
        region_id: u32,
        cur_ptr: [*]const u64,
        os_ptr: ?[*]u64,
        oa_ptr: ?[*]u64,
        out_val: ?*u64,
    ) callconv(.c) c_int {
        const ctx = host_ctx orelse return 1;
        const self: *HostRuntime = @ptrCast(@alignCast(ctx));
        assert(worker_id < self.workers.len);
        assert(region_id < self.prog.host_regions.len);
        const ok = self.eval_region(
            worker_id,
            region_id,
            cur_ptr,
            os_ptr,
            oa_ptr,
            out_val,
        ) catch return 1;
        return if (ok) 0 else 1;
    }

    fn worker_memo_cap(self: *const HostRuntime) usize {
        assert(self.workers.len >= 1 and self.workers.len <= 256);
        const per = @max(memo_init_slots, memo_max_slots / self.workers.len);
        const cap = @as(usize, 1) << std.math.log2_int(usize, per);
        assert(cap >= memo_init_slots and std.math.isPowerOfTwo(cap));
        return cap;
    }

    fn ensure_worker_memo(self: *const HostRuntime, hw: *HostWorker) Allocator.Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        const cap = self.worker_memo_cap();
        if (hw.memo.len == 0) {
            const mem = try self.gpa.alloc(MemoEntry, memo_init_slots);
            @memset(mem, .{});
            hw.memo = mem;
            hw.memo_used = 0;
            return;
        }
        assert(std.math.isPowerOfTwo(hw.memo.len));
        if ((hw.memo_used + 1) * 2 <= hw.memo.len or hw.memo.len >= cap) return;
        const new_len = @min(hw.memo.len * 4, cap);
        const next = try self.gpa.alloc(MemoEntry, new_len);
        @memset(next, .{});
        var new_used: usize = 0;
        for (hw.memo) |e| {
            if (e.tag < 2) continue;
            const eh = hash_key(e.group, &e.key, self.lanes);
            memo_store(next, &new_used, e.group, &e.key, &e.val, self.lanes, eh, e.tag);
        }
        self.gpa.free(hw.memo);
        hw.memo = next;
        hw.memo_used = new_used;
    }

    fn eval_region(
        self: *HostRuntime,
        wid: u32,
        rid: u32,
        cur_ptr: [*]const u64,
        os_ptr: ?[*]u64,
        oa_ptr: ?[*]u64,
        out_val: ?*u64,
    ) !bool {
        assert(wid < self.workers.len);
        assert(rid < self.prog.host_regions.len);
        const reg = self.prog.host_regions[rid];
        const hw = &self.workers[wid];
        const lanes: usize = self.lanes;

        var cur_w: WordVal = gpu_ir.word_zero;
        for (0..lanes) |i| cur_w[i] = cur_ptr[i];

        var key_w: WordVal = gpu_ir.word_zero;
        for (0..lanes) |i| key_w[i] = cur_w[i] & reg.read_word_mask[i];

        const h = hash_key(reg.memo_group, &key_w, lanes);
        const tag = (h | 2) & ~@as(u64, 1);
        if (!reg.reads_primed and hw.memo.len > 0) {
            var hit_w: WordVal = gpu_ir.word_zero;
            if (memo_lookup(hw.memo, reg.memo_group, &key_w, lanes, h, tag, &hit_w)) {
                hw.hits += 1;
                return self.apply_result(reg, &hit_w, os_ptr, oa_ptr, out_val);
            }
        }
        hw.misses += 1;
        var res_w: WordVal = gpu_ir.word_zero;
        const ok = try self.compute_miss(hw, rid, reg, cur_w, os_ptr, &res_w);
        if (!ok) return false;
        if (!reg.reads_primed) {
            try self.ensure_worker_memo(hw);
            memo_store(hw.memo, &hw.memo_used, reg.memo_group, &key_w, &res_w, lanes, h, tag);
        }
        return self.apply_result(reg, &res_w, os_ptr, oa_ptr, out_val);
    }

    fn apply_result(
        self: *const HostRuntime,
        reg: HostRegion,
        res: *const WordVal,
        os_ptr: ?[*]u64,
        oa_ptr: ?[*]u64,
        out_val: ?*u64,
    ) bool {
        assert(self.lanes >= 1 and self.lanes <= 8);
        if (reg.kind == .eval_scalar) {
            const dst = out_val orelse return false;
            dst.* = res[0];
            return true;
        }
        const os = os_ptr orelse return false;
        const oa = oa_ptr orelse return false;
        assert(reg.target_bits <= 511);
        return write_packed_bits(
            self.lanes,
            self.prog.state_mask,
            os,
            oa,
            res,
            reg.target_off,
            reg.target_bits,
            reg.target_patch,
        );
    }

    fn decode_masked(
        self: *const HostRuntime,
        hw: *HostWorker,
        word: WordVal,
        mask: u64,
        out: *[64]Id,
    ) bool {
        assert(self.prog.host_var_doms.len <= 64);
        assert(self.lanes >= 1);
        const pool = &hw.env.pool;
        const kind = self.prog.word_kind;
        var m = mask;
        while (m != 0) {
            const vi: u6 = @intCast(@ctz(m));
            m &= m - 1;
            const vd = self.prog.host_var_doms[vi];
            const bits = self.prog.host_doms[vd.dom].bits;
            if (bits <= 64) {
                const raw = gpu_ir.word_get_field(kind, word, vd.offset, bits);
                const slot: usize = @intCast(ir.mix64(raw ^ @as(u64, vi)) & var_cache_mask);
                const ce = &hw.var_cache[slot];
                if (ce.epoch == hw.var_cache_epoch and ce.vi == vi and ce.bits == raw) {
                    out[vi] = ce.val;
                    continue;
                }
                const dec = decode_dom(
                    pool,
                    self.prog.host_doms,
                    self.subset_meta,
                    kind,
                    word,
                    vd.dom,
                    vd.offset,
                ) catch return false;
                ce.* = .{ .epoch = hw.var_cache_epoch, .vi = vi, .bits = raw, .val = dec };
                out[vi] = dec;
                continue;
            }
            out[vi] = decode_dom(
                pool,
                self.prog.host_doms,
                self.subset_meta,
                kind,
                word,
                vd.dom,
                vd.offset,
            ) catch return false;
        }
        return true;
    }

    fn compute_miss(
        self: *const HostRuntime,
        hw: *HostWorker,
        rid: u32,
        reg: HostRegion,
        cur_w: WordVal,
        os_ptr: ?[*]u64,
        res_out: *WordVal,
    ) !bool {
        const env = &hw.env;
        const nvars = env.var_count();
        assert(nvars == self.prog.host_var_doms.len);
        assert(nvars <= 64);

        if (env.pool.scratch_count() >= scratch_reset_cap) {
            env.reset_scratch();
            hw.var_cache_epoch +%= 1;
            if (hw.var_cache_epoch == 0) hw.var_cache_epoch = 1;
        }
        env.pool.err_msg.clearRetainingCapacity();
        env.cells.shrinkRetainingCapacity(env.cells_frozen);

        var cur_vals: [64]Id = @splat(none);
        var nxt_vals: [64]Id = @splat(none);
        if (!self.decode_masked(hw, cur_w, reg.read_vars_mask, &cur_vals)) return false;
        var nxt_slice: ?[]const Id = null;
        if (reg.reads_primed) {
            const os = os_ptr orelse return false;
            var nxt_w: WordVal = gpu_ir.word_zero;
            for (0..self.lanes) |i| nxt_w[i] = os[i];
            const all_m = ir.mask64(@intCast(nvars));
            if (!self.decode_masked(hw, nxt_w, all_m, &nxt_vals)) return false;
            nxt_slice = nxt_vals[0..nvars];
        }
        _ = rid;
        const entry = if (reg.memo_group < self.group_entries.len)
            self.group_entries[reg.memo_group]
        else
            general_ir.invalid_pc;
        var val: Id = none;
        if (entry != general_ir.invalid_pc) {
            hw.vm.skip_top_rec_memo = !reg.reads_primed;
            switch (try hw.vm.eval_val(&self.vm_model, entry, env, cur_vals[0..nvars], nxt_slice)) {
                .ok => |v| val = v,
                .eval_failed => return false,
                .fallback => {},
            }
        }
        if (val == none) {
            val = (try eval_ast_fallback(env, reg, cur_vals[0..nvars], nxt_slice)) orelse
                return false;
        }
        if (reg.kind == .eval_scalar) {
            res_out[0] = encode_scalar(&env.pool, self.prog.host_doms, reg.target_dom, val) catch
                return false;
            return true;
        }
        encode_dom(
            &env.pool,
            self.prog.host_doms,
            self.prog.word_kind,
            reg.target_dom,
            0,
            val,
            res_out,
        ) catch return false;
        return true;
    }

    fn eval_ast_fallback(
        env: *eval.ModelEnv,
        reg: HostRegion,
        cur_vals: []const Id,
        nxt_slice: ?[]const Id,
    ) Allocator.Error!?Id {
        assert(reg.base_env < env.cells.items.len);
        assert(cur_vals.len == env.var_count());
        var bind_env = reg.base_env;
        for (reg.bindings) |b| {
            const id: u32 = @intCast(env.cells.items.len);
            try env.cells.append(env.gpa, .{
                .kind = .val,
                .name = b.name,
                .next = bind_env,
                .scope = env.cells.items[bind_env].scope,
                .a = b.val,
                .b = 0,
            });
            bind_env = id;
        }
        const pred: eval.Pred = .{ .name = none, .node = reg.node, .env = bind_env };
        return env.eval_value(pred, cur_vals, nxt_slice) catch null;
    }
};

fn hash_key(group: u16, key: *const WordVal, lanes: usize) u64 {
    assert(lanes >= 1 and lanes <= 8);
    var h: u64 = ir.mix64(@as(u64, group) ^ 0x9e3779b97f4a7c15);
    for (0..lanes) |i| h = ir.mix64(h ^ key[i]);
    assert(lanes <= 8);
    return h;
}

fn memo_lookup(
    memo: []const MemoEntry,
    group: u16,
    key: *const WordVal,
    lanes: usize,
    h: u64,
    tag: u64,
    out_val: *WordVal,
) bool {
    assert(memo.len > 0 and std.math.isPowerOfTwo(memo.len));
    assert(tag >= 2);
    const mask = memo.len - 1;
    const base: usize = @intCast(h & mask);
    for (0..memo_probe) |p| {
        const e = &memo[(base + p) & mask];
        if (e.tag == 0) return false;
        if (e.tag == tag and e.group == group and
            std.mem.eql(u64, e.key[0..lanes], key[0..lanes]))
        {
            @memcpy(out_val[0..lanes], e.val[0..lanes]);
            return true;
        }
    }
    return false;
}

fn memo_store(
    memo: []MemoEntry,
    used: *usize,
    group: u16,
    key: *const WordVal,
    val: *const WordVal,
    lanes: usize,
    h: u64,
    tag: u64,
) void {
    assert(memo.len > 0 and std.math.isPowerOfTwo(memo.len));
    assert(tag >= 2);
    const mask = memo.len - 1;
    const base: usize = @intCast(h & mask);
    var target: usize = base;
    for (0..memo_probe) |p| {
        const idx = (base + p) & mask;
        const e = &memo[idx];
        if (e.tag == 0) {
            target = idx;
            used.* += 1;
            break;
        }
        if (e.tag == tag and e.group == group and
            std.mem.eql(u64, e.key[0..lanes], key[0..lanes]))
        {
            target = idx;
            break;
        }
    }
    memo[target].tag = tag;
    memo[target].group = group;
    @memcpy(memo[target].key[0..lanes], key[0..lanes]);
    @memcpy(memo[target].val[0..lanes], val[0..lanes]);
}

fn build_subset_meta(
    gpa: Allocator,
    pool: *value.ValuePool,
    doms: []const HostDom,
) Allocator.Error![]SubsetMeta {
    assert(doms.len <= 65536);
    const out = try gpa.alloc(SubsetMeta, doms.len);
    for (out) |*m| m.* = .{};
    errdefer free_subset_meta(gpa, out);
    for (doms, out) |d, *m| {
        if (d.kind != .subset) continue;
        const xs = d.kind.subset;
        if (xs.len == 0 or xs.len > 512) continue;
        var deep = true;
        for (xs) |id| {
            if (!pool.get(id).deep) {
                deep = false;
                break;
            }
        }
        if (!deep) continue;
        const items = try gpa.alloc(SubsetItem, xs.len);
        for (xs, 0..) |id, i| items[i] = .{ .bit = @intCast(i), .id = id };
        var ok = true;
        var i: usize = 1;
        while (i < items.len) : (i += 1) {
            const cur = items[i];
            var j = i;
            while (j > 0) : (j -= 1) {
                const ord = pool.value_cmp(items[j - 1].id, cur.id) catch {
                    ok = false;
                    break;
                };
                if (ord == .lt) break;
                if (ord == .eq) {
                    ok = false;
                    break;
                }
                items[j] = items[j - 1];
            }
            if (!ok) break;
            items[j] = cur;
        }
        if (!ok) {
            gpa.free(items);
            continue;
        }
        var ident = true;
        for (items, 0..) |it, idx| {
            if (it.bit != idx) {
                ident = false;
                break;
            }
        }
        m.* = .{ .items = items, .sorted = true, .identity = ident };
    }
    assert(out.len == doms.len);
    return out;
}

fn free_subset_meta(gpa: Allocator, smeta: []SubsetMeta) void {
    assert(smeta.len <= 65536);
    for (smeta) |m| {
        if (m.items.len > 0) gpa.free(m.items);
    }
    if (smeta.len > 0) gpa.free(smeta);
}
fn write_packed_bits(
    lanes: u8,
    smask: WordVal,
    os: [*]u64,
    oa: [*]u64,
    src: *const WordVal,
    off: u16,
    bits: u16,
    patch: bool,
) bool {
    assert(lanes >= 1 and lanes <= 8);
    assert(bits <= 511);
    const kind_bits: u32 = @as(u32, lanes) * 64;
    if (@as(u32, off) + bits > kind_bits) return false;
    var m: WordVal = gpu_ir.word_zero;
    var v: WordVal = gpu_ir.word_zero;
    var pos: u32 = 0;
    while (pos < bits) {
        const chunk: u32 = @min(bits - pos, 64);
        const raw = gpu_ir.word_get_field(.w512, src.*, pos, chunk);
        const dst_off: u32 = off + pos;
        const ln = dst_off / 64;
        const sh: u6 = @truncate(dst_off);
        const cm = ir.mask64(chunk);
        m[ln] |= cm << sh;
        v[ln] |= raw << sh;
        if (@as(u32, sh) + chunk > 64) {
            const rem: u6 = @intCast(64 - @as(u32, sh));
            m[ln + 1] |= cm >> rem;
            v[ln + 1] |= raw >> rem;
        }
        pos += chunk;
    }
    for (0..lanes) |i| {
        if ((m[i] & ~smask[i]) != 0) return false;
        const ov = oa[i] & m[i];
        if (patch) {
            if (ov != m[i]) return false;
        } else if ((ov & v[i]) != (ov & os[i])) {
            return false;
        }
    }
    for (0..lanes) |i| {
        os[i] = (os[i] & ~m[i]) | (v[i] & m[i]);
        oa[i] |= m[i];
    }
    return true;
}

// =========================================================================
// Iterative Packed State <-> ValueId Codec (Zero Recursion)
// =========================================================================

const CodecErr = error{ Bail, EvalFailed, OutOfMemory };

fn decode_dom(
    p: *value.ValuePool,
    doms: []const HostDom,
    smeta: []const SubsetMeta,
    kind: gpu_ir.WordKind,
    word: WordVal,
    root_dom: u32,
    root_off: u16,
) CodecErr!Id {
    assert(root_dom < doms.len);
    assert(root_off < gpu_ir.kind_bits(kind));
    const Frame = struct { dom: u32, off: u16, phase: u16 = 0, base: usize = 0 };
    var stk: [64]Frame = undefined;
    var sp: usize = 1;
    stk[0] = .{ .dom = root_dom, .off = root_off };
    var vals: [512]Id = undefined;
    var vp: usize = 0;

    while (sp > 0) {
        const f = &stk[sp - 1];
        const node = doms[f.dom];
        switch (node.kind) {
            .boolean, .integer, .enumeration, .subset => {
                const v = try decode_leaf(p, kind, word, node, smeta[f.dom], f.off);
                if (vp >= vals.len) return error.Bail;
                vals[vp] = v;
                vp += 1;
                sp -= 1;
            },
            .record => |fields| try step_decode_rec(p, &stk, &sp, &vals, &vp, f, fields),
            .function => |fn_d| try step_decode_fcn(p, &stk, &sp, &vals, &vp, f, fn_d),
            .sequence => |sd| try step_decode_seq(p, kind, word, &stk, &sp, &vals, &vp, f, sd),
        }
    }
    assert(vp == 1);
    return vals[0];
}

fn decode_leaf(
    p: *value.ValuePool,
    kind: gpu_ir.WordKind,
    word: WordVal,
    node: HostDom,
    meta: SubsetMeta,
    off: u16,
) CodecErr!Id {
    assert(off <= gpu_ir.kind_bits(kind));
    assert(node.bits <= 511);
    return switch (node.kind) {
        .boolean => p.mk_bool(gpu_ir.word_get_field(kind, word, off, 1) != 0),
        .integer => |r| blk: {
            const raw = gpu_ir.word_get_field(kind, word, off, node.bits);
            const v = @as(i64, r.lo) + @as(i64, @intCast(raw));
            if (v > r.hi) return error.Bail;
            break :blk try p.mk_int(v);
        },
        .enumeration => |xs| blk: {
            const raw = gpu_ir.word_get_field(kind, word, off, node.bits);
            if (raw >= xs.len) return error.Bail;
            break :blk xs[@intCast(raw)];
        },
        .subset => |xs| try decode_subset_leaf(p, kind, word, xs, meta, off),
        else => unreachable,
    };
}

fn decode_subset_leaf(
    p: *value.ValuePool,
    kind: gpu_ir.WordKind,
    word: WordVal,
    xs: []const Id,
    meta: SubsetMeta,
    off: u16,
) CodecErr!Id {
    assert(xs.len <= 512);
    assert(off <= gpu_ir.kind_bits(kind));
    var elems: [512]Id = undefined;
    var n: usize = 0;
    if (meta.sorted) {
        if (xs.len <= 64) {
            const mask = gpu_ir.word_get_field(kind, word, off, @intCast(xs.len));
            if (meta.identity) {
                var m = mask;
                while (m != 0) {
                    const b: usize = @intCast(@ctz(m));
                    m &= m - 1;
                    elems[n] = xs[b];
                    n += 1;
                }
            } else {
                for (meta.items) |it| {
                    if (((mask >> @intCast(it.bit)) & 1) != 0) {
                        elems[n] = it.id;
                        n += 1;
                    }
                }
            }
        } else {
            for (meta.items) |it| {
                if (gpu_ir.word_test_bit(kind, word, off + it.bit)) {
                    elems[n] = it.id;
                    n += 1;
                }
            }
        }
        return try p.mk_set_sorted(.scratch, elems[0..n]);
    }
    for (xs, 0..) |el, i| {
        if (gpu_ir.word_test_bit(kind, word, off + @as(u32, @intCast(i)))) {
            elems[n] = el;
            n += 1;
        }
    }
    return try p.mk_set(elems[0..n]);
}

fn step_decode_rec(
    p: *value.ValuePool,
    stk: anytype,
    sp: *usize,
    vals: *[512]Id,
    vp: *usize,
    f: anytype,
    fields: []const gpu_ir.HostRecField,
) CodecErr!void {
    assert(fields.len > 0 and fields.len <= 64);
    if (f.phase == 0) f.base = vp.*;
    if (f.phase < fields.len) {
        const rf = fields[f.phase];
        f.phase += 1;
        if (sp.* >= stk.len) return error.Bail;
        stk[sp.*] = .{ .dom = rf.dom, .off = f.off + rf.rel_off };
        sp.* += 1;
        return;
    }
    var names: [64]ast.StrId = undefined;
    for (fields, 0..) |rf, i| names[i] = rf.name;
    const rec = try p.mk_record(names[0..fields.len], vals[f.base..][0..fields.len]);
    vp.* = f.base + 1;
    vals[f.base] = rec;
    sp.* -= 1;
    assert(vp.* <= vals.len);
}

fn step_decode_fcn(
    p: *value.ValuePool,
    stk: anytype,
    sp: *usize,
    vals: *[512]Id,
    vp: *usize,
    f: anytype,
    fn_d: anytype,
) CodecErr!void {
    assert(fn_d.keys.len > 0 and fn_d.keys.len <= 256);
    if (f.phase == 0) f.base = vp.*;
    if (f.phase < fn_d.keys.len) {
        const ki = f.phase;
        f.phase += 1;
        if (sp.* >= stk.len) return error.Bail;
        stk[sp.*] = .{ .dom = fn_d.elem, .off = f.off + ki * fn_d.elem_bits };
        sp.* += 1;
        return;
    }
    const fcn = try p.mk_fcn_pairs(fn_d.keys, vals[f.base..][0..fn_d.keys.len]);
    vp.* = f.base + 1;
    vals[f.base] = fcn;
    sp.* -= 1;
    assert(vp.* <= vals.len);
}

fn step_decode_seq(
    p: *value.ValuePool,
    kind: gpu_ir.WordKind,
    word: WordVal,
    stk: anytype,
    sp: *usize,
    vals: *[512]Id,
    vp: *usize,
    f: anytype,
    sd: anytype,
) CodecErr!void {
    assert(sd.capacity <= 64);
    const len_u64 = gpu_ir.word_get_field(kind, word, f.off, sd.len_bits);
    if (len_u64 > sd.capacity) return error.Bail;
    const len: u16 = @intCast(len_u64);
    if (f.phase == 0) f.base = vp.*;
    if (f.phase < len) {
        const ei = f.phase;
        f.phase += 1;
        if (sp.* >= stk.len) return error.Bail;
        stk[sp.*] = .{
            .dom = sd.elem,
            .off = f.off + sd.len_bits + ei * sd.elem_bits,
        };
        sp.* += 1;
        return;
    }
    const tup = try p.mk_tuple(vals[f.base..][0..len]);
    vp.* = f.base + 1;
    vals[f.base] = tup;
    sp.* -= 1;
    assert(vp.* <= vals.len);
}

fn encode_scalar(p: *value.ValuePool, doms: []const HostDom, dom: u32, val: Id) CodecErr!u64 {
    assert(dom < doms.len);
    assert(val != none);
    const node = doms[dom];
    return switch (node.kind) {
        .boolean => blk: {
            if (p.tag(val) != .bool_v) return error.Bail;
            break :blk @intFromBool(p.get(val).i != 0);
        },
        .integer => |r| blk: {
            if (p.tag(val) != .int_v) return error.Bail;
            const iv = p.int_of(val);
            if (iv < r.lo or iv > r.hi) return error.Bail;
            break :blk @bitCast(iv);
        },
        .enumeration => |xs| try find_val_idx(p, xs, val),
        .subset => |xs| blk: {
            if (xs.len > 64 or !p.is_set(val) or !p.enumerable(val)) return error.Bail;
            const set = try p.elems(val);
            const cnt = p.elem_count(set);
            var mask: u64 = 0;
            for (0..cnt) |i| {
                const idx = try find_val_idx(p, xs, p.elem_at(set, @intCast(i)));
                mask |= @as(u64, 1) << @intCast(idx);
            }
            break :blk mask;
        },
        else => error.Bail,
    };
}

fn find_val_idx(p: *value.ValuePool, xs: []const Id, needle: Id) CodecErr!u64 {
    assert(needle != none);
    assert(xs.len <= 512);
    for (xs, 0..) |x, i| {
        if (x == needle or try p.value_eq(x, needle)) return @intCast(i);
    }
    return error.Bail;
}

fn push_encode_rec(
    p: *value.ValuePool,
    stk: anytype,
    sp: *usize,
    fields: []const gpu_ir.HostRecField,
    off: u16,
    val: Id,
) CodecErr!void {
    assert(fields.len > 0);
    if (p.tag(val) != .record) return error.Bail;
    const re = p.get(val);
    if (re.n != fields.len) return error.Bail;
    for (fields, 0..) |rf, i| {
        if (p.kid(val, @intCast(i)) != rf.name) return error.Bail;
        if (sp.* >= stk.len) return error.Bail;
        stk[sp.*] = .{
            .dom = rf.dom,
            .off = off + rf.rel_off,
            .val = p.kid(val, @intCast(re.n + i)),
        };
        sp.* += 1;
    }
    assert(sp.* <= stk.len);
}

fn push_encode_fcn(
    p: *value.ValuePool,
    stk: anytype,
    sp: *usize,
    fd: anytype,
    off: u16,
    val: Id,
) CodecErr!void {
    assert(fd.keys.len > 0);
    if (p.tag(val) != .fcn) return error.Bail;
    const fe = p.get(val);
    if (fe.n != fd.keys.len) return error.Bail;
    for (fd.keys, 0..) |k, ki| {
        var found: ?Id = null;
        for (0..fe.n) |j| {
            if (try p.value_eq(p.kid(val, @intCast(j)), k)) {
                found = p.kid(val, @intCast(fe.n + j));
                break;
            }
        }
        const fv = found orelse return error.Bail;
        if (sp.* >= stk.len) return error.Bail;
        stk[sp.*] = .{
            .dom = fd.elem,
            .off = off + @as(u16, @intCast(ki)) * fd.elem_bits,
            .val = fv,
        };
        sp.* += 1;
    }
    assert(sp.* <= stk.len);
}

fn encode_dom(
    p: *value.ValuePool,
    doms: []const HostDom,
    kind: gpu_ir.WordKind,
    root_dom: u32,
    root_off: u16,
    root_val: Id,
    word: *WordVal,
) CodecErr!void {
    assert(root_dom < doms.len);
    assert(root_val != none);
    const Task = struct { dom: u32, off: u16, val: Id };
    var stk: [256]Task = undefined;
    var sp: usize = 1;
    stk[0] = .{ .dom = root_dom, .off = root_off, .val = root_val };

    while (sp > 0) {
        sp -= 1;
        const t = stk[sp];
        const node = doms[t.dom];
        switch (node.kind) {
            .boolean => {
                if (p.tag(t.val) != .bool_v) return error.Bail;
                const b: u64 = @intFromBool(p.get(t.val).i != 0);
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, 1, b);
            },
            .integer => |r| {
                if (p.tag(t.val) != .int_v) return error.Bail;
                const iv = p.int_of(t.val);
                if (iv < r.lo or iv > r.hi) return error.Bail;
                const code: u64 = @intCast(iv - r.lo);
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, node.bits, code);
            },
            .enumeration => |xs| {
                const idx = try find_val_idx(p, xs, t.val);
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, node.bits, idx);
            },
            .subset => |xs| {
                if (!p.is_set(t.val) or !p.enumerable(t.val)) return error.Bail;
                const set = try p.elems(t.val);
                const cnt = p.elem_count(set);
                for (0..cnt) |i| {
                    const idx = try find_val_idx(p, xs, p.elem_at(set, @intCast(i)));
                    word.* = gpu_ir.word_set_bit(kind, word.*, t.off + @as(u32, @intCast(idx)));
                }
            },
            .sequence => |sd| {
                if (p.tag(t.val) != .tuple) return error.Bail;
                const te = p.get(t.val);
                if (te.n > sd.capacity) return error.Bail;
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, sd.len_bits, te.n);
                for (0..te.n) |ei| {
                    if (sp >= stk.len) return error.Bail;
                    stk[sp] = .{
                        .dom = sd.elem,
                        .off = t.off + sd.len_bits + @as(u16, @intCast(ei)) * sd.elem_bits,
                        .val = p.kid(t.val, @intCast(ei)),
                    };
                    sp += 1;
                }
            },
            .record => |fields| try push_encode_rec(p, &stk, &sp, fields, t.off, t.val),
            .function => |fd| try push_encode_fcn(p, &stk, &sp, fd, t.off, t.val),
        }
    }
}

test "gpu_host_rt: lazy small memo starts at 0 bytes and grows cleanly without leaks" {
    const gpu_lower = @import("gpu_lower.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla_src =
        \\---- MODULE HostMemoLazy ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\RECURSIVE SumTo(_)
        \\SumTo(n) == IF n = 0 THEN 0 ELSE n + SumTo(n - 1)
        \\TypeOK == x \in 0..6
        \\Init == x = 0
        \\Next == x' = SumTo(x)
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_lower.try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.host_regions.len > 0);

    var rt = try HostRuntime.init(gpa, &loaded.env, &prog, 1);
    defer rt.deinit();
    try testing.expectEqual(@as(usize, 0), rt.workers[0].memo.len);

    var cur: [8]u64 = .{ 2, 0, 0, 0, 0, 0, 0, 0 };
    var out_v: u64 = 0;
    try testing.expectEqual(@as(c_int, 0), HostRuntime.eval_c(&rt, 0, 0, &cur, null, null, &out_v));
    try testing.expectEqual(@as(u64, 3), out_v);
    try testing.expectEqual(memo_init_slots, rt.workers[0].memo.len);
    try testing.expectEqual(@as(c_int, 0), HostRuntime.eval_c(&rt, 0, 0, &cur, null, null, &out_v));
    try testing.expectEqual(@as(u64, 1), rt.workers[0].hits);

    for (0..600) |i| {
        try rt.ensure_worker_memo(&rt.workers[0]);
        var k: WordVal = gpu_ir.word_zero;
        k[0] = @intCast(i + 100);
        var v: WordVal = gpu_ir.word_zero;
        v[0] = @intCast(i * 3 + 7);
        const h = hash_key(1, &k, rt.lanes);
        const tag = (h | 2) & ~@as(u64, 1);
        memo_store(rt.workers[0].memo, &rt.workers[0].memo_used, 1, &k, &v, rt.lanes, h, tag);
    }
    try testing.expectEqual(@as(usize, 4096), rt.workers[0].memo.len);
    var hits: usize = 0;
    for (0..600) |i| {
        var k: WordVal = gpu_ir.word_zero;
        k[0] = @intCast(i + 100);
        var out_hit: WordVal = gpu_ir.word_zero;
        const h = hash_key(1, &k, rt.lanes);
        const tag = (h | 2) & ~@as(u64, 1);
        if (memo_lookup(rt.workers[0].memo, 1, &k, rt.lanes, h, tag, &out_hit)) {
            try testing.expectEqual(@as(u64, i * 3 + 7), out_hit[0]);
            hits += 1;
        }
    }
    try testing.expect(hits >= 550);
}
