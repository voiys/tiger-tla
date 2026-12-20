//! Self-contained WebAssembly binary module encoder (`ModuleBuilder`, `FuncBuilder`).
//! Core 1.0 + sign-extension ops (`i64.extend32_s` = `0xC4`), sections 1, 2, 3, 7, 10.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ByteList = std.ArrayList(u8);

pub const magic = [8]u8{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 };
pub const val_i32: u8 = 0x7F;
pub const val_i64: u8 = 0x7E;
pub const block_void: u8 = 0x40;

const sec_type: u8 = 1;
const sec_import: u8 = 2;
const sec_function: u8 = 3;
const sec_export: u8 = 7;
const sec_code: u8 = 10;
const desc_func: u8 = 0x00;
const desc_mem: u8 = 0x02;

pub const op_unreachable: u8 = 0x00;
pub const op_nop: u8 = 0x01;
pub const op_block: u8 = 0x02;
pub const op_loop: u8 = 0x03;
pub const op_if: u8 = 0x04;
pub const op_else: u8 = 0x05;
pub const op_end: u8 = 0x0B;
pub const op_br: u8 = 0x0C;
pub const op_br_if: u8 = 0x0D;
pub const op_return: u8 = 0x0F;
pub const op_call: u8 = 0x10;
pub const op_drop: u8 = 0x1A;
pub const op_select: u8 = 0x1B;
pub const op_local_get: u8 = 0x20;
pub const op_local_set: u8 = 0x21;
pub const op_local_tee: u8 = 0x22;
pub const op_i32_load: u8 = 0x28;
pub const op_i64_load: u8 = 0x29;
pub const op_i32_load8_u: u8 = 0x2D;
pub const op_i32_load16_u: u8 = 0x2F;
pub const op_i32_store: u8 = 0x36;
pub const op_i64_store: u8 = 0x37;
pub const op_i32_store8: u8 = 0x3A;
pub const op_i32_const: u8 = 0x41;
pub const op_i64_const: u8 = 0x42;

pub const op_i32_eqz: u8 = 0x45;
pub const op_i32_eq: u8 = 0x46;
pub const op_i32_ne: u8 = 0x47;
pub const op_i32_lt_s: u8 = 0x48;
pub const op_i32_lt_u: u8 = 0x49;
pub const op_i32_gt_s: u8 = 0x4A;
pub const op_i32_gt_u: u8 = 0x4B;
pub const op_i32_le_s: u8 = 0x4C;
pub const op_i32_le_u: u8 = 0x4D;
pub const op_i32_ge_s: u8 = 0x4E;
pub const op_i32_ge_u: u8 = 0x4F;

pub const op_i64_eqz: u8 = 0x50;
pub const op_i64_eq: u8 = 0x51;
pub const op_i64_ne: u8 = 0x52;
pub const op_i64_lt_s: u8 = 0x53;
pub const op_i64_lt_u: u8 = 0x54;
pub const op_i64_gt_s: u8 = 0x55;
pub const op_i64_gt_u: u8 = 0x56;
pub const op_i64_le_s: u8 = 0x57;
pub const op_i64_le_u: u8 = 0x58;
pub const op_i64_ge_s: u8 = 0x59;
pub const op_i64_ge_u: u8 = 0x5A;

pub const op_i32_clz: u8 = 0x67;
pub const op_i32_ctz: u8 = 0x68;
pub const op_i32_popcnt: u8 = 0x69;
pub const op_i32_add: u8 = 0x6A;
pub const op_i32_sub: u8 = 0x6B;
pub const op_i32_mul: u8 = 0x6C;
pub const op_i32_and: u8 = 0x71;
pub const op_i32_or: u8 = 0x72;
pub const op_i32_xor: u8 = 0x73;
pub const op_i32_shl: u8 = 0x74;
pub const op_i32_shr_s: u8 = 0x75;
pub const op_i32_shr_u: u8 = 0x76;
pub const op_i32_rotl: u8 = 0x77;
pub const op_i32_rotr: u8 = 0x78;

pub const op_i64_clz: u8 = 0x79;
pub const op_i64_ctz: u8 = 0x7A;
pub const op_i64_popcnt: u8 = 0x7B;
pub const op_i64_add: u8 = 0x7C;
pub const op_i64_sub: u8 = 0x7D;
pub const op_i64_mul: u8 = 0x7E;
pub const op_i64_and: u8 = 0x83;
pub const op_i64_or: u8 = 0x84;
pub const op_i64_xor: u8 = 0x85;
pub const op_i64_shl: u8 = 0x86;
pub const op_i64_shr_s: u8 = 0x87;
pub const op_i64_shr_u: u8 = 0x88;
pub const op_i64_rotl: u8 = 0x89;
pub const op_i64_rotr: u8 = 0x8A;

pub const op_i32_wrap_i64: u8 = 0xA7;
pub const op_i64_extend_i32_s: u8 = 0xAC;
pub const op_i64_extend_i32_u: u8 = 0xAD;
pub const op_i32_extend8_s: u8 = 0xC0;
pub const op_i32_extend16_s: u8 = 0xC1;
pub const op_i64_extend8_s: u8 = 0xC2;
pub const op_i64_extend16_s: u8 = 0xC3;
pub const op_i64_extend32_s: u8 = 0xC4;

pub fn append_leb_u32(gpa: Allocator, out: *ByteList, value: u32) error{OutOfMemory}!void {
    var v = value;
    var count: u8 = 0;
    while (true) {
        var b: u8 = @intCast(v & 0x7F);
        v >>= 7;
        if (v != 0) b |= 0x80;
        try out.append(gpa, b);
        count += 1;
        if (v == 0) break;
    }
    assert(count >= 1);
    assert(count <= 5);
}

pub fn append_leb_i64(gpa: Allocator, out: *ByteList, value: i64) error{OutOfMemory}!void {
    var v = value;
    var count: u8 = 0;
    while (true) {
        const b: u8 = @intCast(@as(u8, @truncate(@as(u64, @bitCast(v)))) & 0x7F);
        v >>= 7;
        const sign = (b & 0x40) != 0;
        const done = (v == 0 and !sign) or (v == -1 and sign);
        try out.append(gpa, if (done) b else b | 0x80);
        count += 1;
        if (done) break;
    }
    assert(count >= 1);
    assert(count <= 10);
}

pub fn append_leb_i32(gpa: Allocator, out: *ByteList, value: i32) error{OutOfMemory}!void {
    const start = out.items.len;
    try append_leb_i64(gpa, out, value);
    assert(out.items.len - start >= 1);
    assert(out.items.len - start <= 5);
}

fn append_name(gpa: Allocator, out: *ByteList, name: []const u8) !void {
    try append_leb_u32(gpa, out, @intCast(name.len));
    try out.appendSlice(gpa, name);
}

fn append_sec(gpa: Allocator, out: *ByteList, id: u8, pay: []const u8) !void {
    assert(id >= 1);
    assert(id <= 12);
    try out.append(gpa, id);
    try append_leb_u32(gpa, out, @intCast(pay.len));
    try out.appendSlice(gpa, pay);
}

pub const FuncBuilder = struct {
    gpa: Allocator,
    param_count: u32,
    locals: ByteList = .empty,
    code: ByteList = .empty,

    pub fn init(gpa: Allocator, params: u32) FuncBuilder {
        assert(params <= 64);
        return .{ .gpa = gpa, .param_count = params };
    }
    pub fn deinit(self: *FuncBuilder) void {
        self.locals.deinit(self.gpa);
        self.code.deinit(self.gpa);
        self.* = undefined;
    }
    pub fn add_local(self: *FuncBuilder, val_type: u8) error{OutOfMemory}!u32 {
        assert(val_type == val_i32 or val_type == val_i64);
        const idx = self.param_count + @as(u32, @intCast(self.locals.items.len));
        try self.locals.append(self.gpa, val_type);
        return idx;
    }
    pub fn emit_op(self: *FuncBuilder, op: u8) !void {
        try self.code.append(self.gpa, op);
    }
    pub fn emit_u32_op(self: *FuncBuilder, op: u8, imm: u32) !void {
        try self.code.append(self.gpa, op);
        try append_leb_u32(self.gpa, &self.code, imm);
    }
    pub fn emit_mem(self: *FuncBuilder, op: u8, al: u32, off: u32) !void {
        assert(al <= 3);
        try self.code.append(self.gpa, op);
        try append_leb_u32(self.gpa, &self.code, al);
        try append_leb_u32(self.gpa, &self.code, off);
    }
    pub fn block(self: *FuncBuilder) !void {
        try self.code.appendSlice(self.gpa, &.{ op_block, block_void });
    }
    pub fn loop(self: *FuncBuilder) !void {
        try self.code.appendSlice(self.gpa, &.{ op_loop, block_void });
    }
    pub fn if_void(self: *FuncBuilder) !void {
        try self.code.appendSlice(self.gpa, &.{ op_if, block_void });
    }
    pub fn else_op(self: *FuncBuilder) !void {
        try self.emit_op(op_else);
    }
    pub fn end(self: *FuncBuilder) !void {
        try self.emit_op(op_end);
    }
    pub fn ret(self: *FuncBuilder) !void {
        try self.emit_op(op_return);
    }
    pub fn unreach(self: *FuncBuilder) !void {
        try self.emit_op(op_unreachable);
    }
    pub fn nop(self: *FuncBuilder) !void {
        try self.emit_op(op_nop);
    }
    pub fn drop(self: *FuncBuilder) !void {
        try self.emit_op(op_drop);
    }
    pub fn select(self: *FuncBuilder) !void {
        try self.emit_op(op_select);
    }
    pub fn br(self: *FuncBuilder, d: u32) !void {
        try self.emit_u32_op(op_br, d);
    }
    pub fn br_if(self: *FuncBuilder, d: u32) !void {
        try self.emit_u32_op(op_br_if, d);
    }
    pub fn call(self: *FuncBuilder, f: u32) !void {
        try self.emit_u32_op(op_call, f);
    }
    pub fn local_get(self: *FuncBuilder, i: u32) !void {
        try self.emit_u32_op(op_local_get, i);
    }
    pub fn local_set(self: *FuncBuilder, i: u32) !void {
        try self.emit_u32_op(op_local_set, i);
    }
    pub fn local_tee(self: *FuncBuilder, i: u32) !void {
        try self.emit_u32_op(op_local_tee, i);
    }
    pub fn i32_const(self: *FuncBuilder, v: i32) !void {
        try self.emit_op(op_i32_const);
        try append_leb_i32(self.gpa, &self.code, v);
    }
    pub fn i32_const_u(self: *FuncBuilder, v: u32) !void {
        try self.i32_const(@bitCast(v));
    }
    pub fn i64_const(self: *FuncBuilder, v: i64) !void {
        try self.emit_op(op_i64_const);
        try append_leb_i64(self.gpa, &self.code, v);
    }
    pub fn i64_const_u(self: *FuncBuilder, v: u64) !void {
        try self.i64_const(@bitCast(v));
    }
    pub fn i32_load(self: *FuncBuilder, al: u32, off: u32) !void {
        try self.emit_mem(op_i32_load, al, off);
    }
    pub fn i64_load(self: *FuncBuilder, al: u32, off: u32) !void {
        try self.emit_mem(op_i64_load, al, off);
    }
    pub fn i32_load8_u(self: *FuncBuilder, al: u32, off: u32) !void {
        try self.emit_mem(op_i32_load8_u, al, off);
    }
    pub fn i32_load16_u(self: *FuncBuilder, al: u32, off: u32) !void {
        try self.emit_mem(op_i32_load16_u, al, off);
    }
    pub fn i32_store(self: *FuncBuilder, al: u32, off: u32) !void {
        try self.emit_mem(op_i32_store, al, off);
    }
    pub fn i32_store8(self: *FuncBuilder, al: u32, off: u32) !void {
        try self.emit_mem(op_i32_store8, al, off);
    }
    pub fn i64_store(self: *FuncBuilder, al: u32, off: u32) !void {
        try self.emit_mem(op_i64_store, al, off);
    }

    pub fn copy_local(self: *FuncBuilder, d: u32, s: u32) !void {
        try self.local_get(s);
        try self.local_set(d);
    }
    pub fn set_const(self: *FuncBuilder, d: u32, v: u64) !void {
        try self.i64_const_u(v);
        try self.local_set(d);
    }
    pub fn get_op(self: *FuncBuilder, l: u32, op: u8) !void {
        try self.local_get(l);
        try self.emit_op(op);
    }
    pub fn bin_ll(self: *FuncBuilder, a: u32, b: u32, op: u8) !void {
        try self.local_get(a);
        try self.local_get(b);
        try self.emit_op(op);
    }
    pub fn const_op(self: *FuncBuilder, v: u64, op: u8) !void {
        try self.i64_const_u(v);
        try self.emit_op(op);
    }
    pub fn get_const_op(self: *FuncBuilder, l: u32, v: u64, op: u8) !void {
        try self.local_get(l);
        try self.const_op(v, op);
    }
    pub fn i64_and_m(self: *FuncBuilder, m: u64) !void {
        if (m != std.math.maxInt(u64)) try self.const_op(m, op_i64_and);
    }
    pub fn i64_sh_op(self: *FuncBuilder, sh: u6, op: u8) !void {
        if (sh != 0) try self.const_op(sh, op);
    }
    pub fn ld_off(self: *FuncBuilder, p: u32, o: u32, w: bool) !void {
        try self.local_get(p);
        if (w) try self.i64_load(3, o) else try self.i32_load(2, o);
    }
    pub fn ld_set(self: *FuncBuilder, d: u32, p: u32, o: u32, w: bool) !void {
        try self.ld_off(p, o, w);
        try self.local_set(d);
    }
    pub fn st_local(self: *FuncBuilder, p: u32, o: u32, v: u32, w: bool) !void {
        try self.local_get(p);
        try self.local_get(v);
        if (w) try self.i64_store(3, o) else try self.i32_store(2, o);
    }
    pub fn st_zero(self: *FuncBuilder, p: u32, o: u32, w: bool) !void {
        try self.local_get(p);
        if (w) {
            try self.i64_const(0);
            try self.i64_store(3, o);
        } else {
            try self.i32_const(0);
            try self.i32_store(2, o);
        }
    }
    pub fn ptr_add(self: *FuncBuilder, p: u32, o: u32) !void {
        try self.local_get(p);
        try self.i32_const_u(o);
        try self.emit_op(op_i32_add);
    }
    pub fn if_ret(self: *FuncBuilder, code: i32) !void {
        try self.if_void();
        try self.i32_const(code);
        try self.ret();
        try self.end();
    }
    pub fn op_if_ret(self: *FuncBuilder, op: u8, code: i32) !void {
        try self.emit_op(op);
        try self.if_ret(code);
    }
    pub fn call_check_ret(self: *FuncBuilder, f: u32, rc: u32) !void {
        try self.call(f);
        try self.local_tee(rc);
        try self.if_void();
        try self.local_get(rc);
        try self.ret();
        try self.end();
    }
    pub fn or_local_bit(self: *FuncBuilder, d: u32, b: u64) !void {
        try self.get_const_op(d, b, op_i64_or);
        try self.local_set(d);
    }

    fn encode_body(self: *const FuncBuilder, gpa: Allocator) error{OutOfMemory}![]u8 {
        var out: ByteList = .empty;
        errdefer out.deinit(gpa);
        var groups: u32 = 0;
        var i: usize = 0;
        while (i < self.locals.items.len) : (groups += 1) {
            const ty = self.locals.items[i];
            while (i < self.locals.items.len and self.locals.items[i] == ty) : (i += 1) {}
        }
        try append_leb_u32(gpa, &out, groups);
        i = 0;
        while (i < self.locals.items.len) {
            const start = i;
            const ty = self.locals.items[i];
            while (i < self.locals.items.len and self.locals.items[i] == ty) : (i += 1) {}
            try append_leb_u32(gpa, &out, @intCast(i - start));
            try out.append(gpa, ty);
        }
        try out.appendSlice(gpa, self.code.items);
        try out.append(gpa, op_end);
        return out.toOwnedSlice(gpa);
    }
};

const ImportEntry = union(enum) {
    mem: struct { module: []const u8, name: []const u8, min_pages: u32 },
    func: struct { module: []const u8, name: []const u8, type_idx: u32 },
};
const ExportEntry = struct { name: []const u8, func_idx: u32 };

pub const ModuleBuilder = struct {
    gpa: Allocator,
    types: std.ArrayList([]u8) = .empty,
    imports: std.ArrayList(ImportEntry) = .empty,
    import_func_count: u32 = 0,
    funcs: std.ArrayList(u32) = .empty,
    exports: std.ArrayList(ExportEntry) = .empty,
    export_names: std.ArrayList([]u8) = .empty,
    bodies: std.ArrayList([]u8) = .empty,

    pub fn init(gpa: Allocator) ModuleBuilder {
        return .{ .gpa = gpa };
    }
    pub fn deinit(self: *ModuleBuilder) void {
        for (self.types.items) |t| self.gpa.free(t);
        self.types.deinit(self.gpa);
        self.imports.deinit(self.gpa);
        self.funcs.deinit(self.gpa);
        self.exports.deinit(self.gpa);
        for (self.export_names.items) |n| self.gpa.free(n);
        self.export_names.deinit(self.gpa);
        for (self.bodies.items) |b| self.gpa.free(b);
        self.bodies.deinit(self.gpa);
        self.* = undefined;
    }
    pub fn add_type(self: *ModuleBuilder, p: []const u8, r: []const u8) !u32 {
        assert(p.len <= 64);
        assert(r.len <= 4);
        var buf: ByteList = .empty;
        errdefer buf.deinit(self.gpa);
        try buf.append(self.gpa, 0x60);
        try append_leb_u32(self.gpa, &buf, @intCast(p.len));
        try buf.appendSlice(self.gpa, p);
        try append_leb_u32(self.gpa, &buf, @intCast(r.len));
        try buf.appendSlice(self.gpa, r);
        const owned = try buf.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(owned);
        const idx: u32 = @intCast(self.types.items.len);
        try self.types.append(self.gpa, owned);
        return idx;
    }
    pub fn add_import_mem(self: *ModuleBuilder, mod: []const u8, name: []const u8, pg: u32) !void {
        assert(self.funcs.items.len == 0);
        assert(pg >= 1);
        try self.imports.append(self.gpa, .{
            .mem = .{ .module = mod, .name = name, .min_pages = pg },
        });
    }
    pub fn add_import_func(self: *ModuleBuilder, mod: []const u8, name: []const u8, ty: u32) !u32 {
        assert(self.funcs.items.len == 0);
        assert(ty < self.types.items.len);
        const fidx = self.import_func_count;
        try self.imports.append(self.gpa, .{
            .func = .{ .module = mod, .name = name, .type_idx = ty },
        });
        self.import_func_count += 1;
        return fidx;
    }
    pub fn add_func(self: *ModuleBuilder, ty: u32, fb: *const FuncBuilder) !u32 {
        assert(ty < self.types.items.len);
        assert(self.funcs.items.len == self.bodies.items.len);
        const body = try fb.encode_body(self.gpa);
        errdefer self.gpa.free(body);
        try self.funcs.append(self.gpa, ty);
        errdefer _ = self.funcs.pop();
        try self.bodies.append(self.gpa, body);
        return self.import_func_count + @as(u32, @intCast(self.funcs.items.len - 1));
    }
    pub fn add_export_func(self: *ModuleBuilder, name: []const u8, fi: u32) !void {
        assert(name.len > 0);
        const owned = try self.gpa.dupe(u8, name);
        errdefer self.gpa.free(owned);
        try self.export_names.append(self.gpa, owned);
        errdefer _ = self.export_names.pop();
        try self.exports.append(self.gpa, .{ .name = owned, .func_idx = fi });
    }
    pub fn finish(self: *const ModuleBuilder) error{OutOfMemory}![]u8 {
        var out: ByteList = .empty;
        errdefer out.deinit(self.gpa);
        try out.appendSlice(self.gpa, &magic);
        try self.enc_sec(&out, sec_type);
        try self.enc_sec(&out, sec_import);
        try self.enc_sec(&out, sec_function);
        try self.enc_sec(&out, sec_export);
        try self.enc_sec(&out, sec_code);
        return out.toOwnedSlice(self.gpa);
    }
    fn enc_sec(self: *const ModuleBuilder, out: *ByteList, id: u8) !void {
        var p: ByteList = .empty;
        defer p.deinit(self.gpa);
        switch (id) {
            sec_type => {
                if (self.types.items.len == 0) return;
                try append_leb_u32(self.gpa, &p, @intCast(self.types.items.len));
                for (self.types.items) |t| try p.appendSlice(self.gpa, t);
            },
            sec_import => {
                if (self.imports.items.len == 0) return;
                try append_leb_u32(self.gpa, &p, @intCast(self.imports.items.len));
                for (self.imports.items) |imp| switch (imp) {
                    .mem => |m| {
                        try append_name(self.gpa, &p, m.module);
                        try append_name(self.gpa, &p, m.name);
                        try p.appendSlice(self.gpa, &.{ desc_mem, 0x00 });
                        try append_leb_u32(self.gpa, &p, m.min_pages);
                    },
                    .func => |f| {
                        try append_name(self.gpa, &p, f.module);
                        try append_name(self.gpa, &p, f.name);
                        try p.append(self.gpa, desc_func);
                        try append_leb_u32(self.gpa, &p, f.type_idx);
                    },
                };
            },
            sec_function => {
                if (self.funcs.items.len == 0) return;
                try append_leb_u32(self.gpa, &p, @intCast(self.funcs.items.len));
                for (self.funcs.items) |ti| try append_leb_u32(self.gpa, &p, ti);
            },
            sec_export => {
                if (self.exports.items.len == 0) return;
                try append_leb_u32(self.gpa, &p, @intCast(self.exports.items.len));
                for (self.exports.items) |e| {
                    try append_name(self.gpa, &p, e.name);
                    try p.append(self.gpa, desc_func);
                    try append_leb_u32(self.gpa, &p, e.func_idx);
                }
            },
            sec_code => {
                if (self.bodies.items.len == 0) return;
                try append_leb_u32(self.gpa, &p, @intCast(self.bodies.items.len));
                for (self.bodies.items) |b| {
                    try append_leb_u32(self.gpa, &p, @intCast(b.len));
                    try p.appendSlice(self.gpa, b);
                }
            },
            else => unreachable,
        }
        try append_sec(self.gpa, out, id, p.items);
    }
};

test "wasm_asm: leb128 edge cases" {
    const t = std.testing;
    var buf: ByteList = .empty;
    defer buf.deinit(t.allocator);
    const Case = struct { v: i64, want: []const u8 };
    const signed = [_]Case{
        .{ .v = 0, .want = &.{0x00} },
        .{ .v = -1, .want = &.{0x7F} },
        .{ .v = std.math.minInt(i32), .want = &.{ 0x80, 0x80, 0x80, 0x80, 0x78 } },
        .{ .v = std.math.maxInt(i32), .want = &.{ 0xFF, 0xFF, 0xFF, 0xFF, 0x07 } },
        .{ .v = std.math.minInt(i64), .want = &.{
            0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7F,
        } },
        .{ .v = std.math.maxInt(i64), .want = &.{
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00,
        } },
    };
    try append_leb_u32(t.allocator, &buf, 624485);
    try t.expectEqualSlices(u8, &.{ 0xE5, 0x8E, 0x26 }, buf.items);
    for (signed) |c| {
        buf.clearRetainingCapacity();
        try append_leb_i64(t.allocator, &buf, c.v);
        try t.expectEqualSlices(u8, c.want, buf.items);
    }
}

test "wasm_asm: module header, section lengths, and i64.extend32_s opcode" {
    const t = std.testing;
    try t.expectEqual(@as(u8, 0xC4), op_i64_extend32_s);
    var mb = ModuleBuilder.init(t.allocator);
    defer mb.deinit();
    const ty = try mb.add_type(&.{val_i64}, &.{val_i64});
    var fb = FuncBuilder.init(t.allocator, 1);
    defer fb.deinit();
    try fb.get_op(0, op_i64_extend32_s);
    try mb.add_export_func("f0", try mb.add_func(ty, &fb));
    const bytes = try mb.finish();
    defer t.allocator.free(bytes);
    try t.expectEqualSlices(u8, &magic, bytes[0..8]);
    var pos: usize = 8;
    for ([_]u8{ sec_type, sec_function, sec_export, sec_code }) |want_id| {
        try t.expectEqual(want_id, bytes[pos]);
        pos += 2 + bytes[pos + 1];
        try t.expect(pos <= bytes.len);
    }
    try t.expectEqual(bytes.len, pos);
    try t.expectEqual(@as(u8, op_i64_extend32_s), bytes[bytes.len - 2]);
    try t.expectEqual(@as(u8, op_end), bytes[bytes.len - 1]);
}
