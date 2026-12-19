//! TLC FP64 fingerprints and GraphViz DotDiGraph output.

const std = @import("std");
const assert = std.debug.assert;
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const Ctx = stdlib.Ctx;
const none = value.none;
const community_util = @import("community_util.zig");

const field = community_util.field;
const simple_paths_max = community_util.simple_paths_max;

// ==================================================================== GraphViz & TLC FP64

/// TLC's 131 irreducible GF(2^64) polynomials (`tlc2.util.FP64.Polys`).
const fp64_polys = [131]u64{
    0x911498ae0e66bad6, 0xda8a0ba66dae0181, 0xc02f176b8f268d9f, 0xd617bb1220fc7812,
    0xc6fd951ad34f9f74, 0xdd1897bd991704d4, 0xf5394c541cbfd343, 0xb1dded37b5c7b8f7,
    0xb713ff61039dc632, 0xdfb340cb2fb03d43, 0xbc3e7e4c5ecb76a3, 0xdbb4b1349cd7058a,
    0xf53e9dcb9e915cdf, 0xca5f58e90dd01848, 0x80e7ff4406891aa1, 0xab541bf881fa8571,
    0xbf274e07ac5499d5, 0x939b1ea933040a4e, 0xb791a595448d75b1, 0x8bf88d6ef85563a2,
    0xecb33ec339513a53, 0xfa2d3e722db5208a, 0xb4e2058aac479d24, 0xafbd6474e7213b82,
    0x98c1694d14ffaeef, 0xe188fb5c0a125e24, 0xfa71cc3865487d80, 0x891135f7c1c94569,
    0xcf77cdd16d22e3e6, 0xeb5e3a1d2e2bb4b5, 0x92f7f5b69cd00c55, 0xa9fbbe40ca3b9ae9,
    0x84a7b33d85295bde, 0xebd4680dbb6fdee2, 0xa31fc46a0583b4d0, 0xa792c94f15de3e49,
    0xd9d60a9feff4521a, 0x9227ba31dfdda04b, 0xfb4c89c607ce162d, 0xa89b3b2e01479cc0,
    0xb35a0c2a28b89f7d, 0x91d0b700b99d9ec2, 0xf0646bbda05020b0, 0xcb5d5f63ce043056,
    0xd276b6a04f42a1b8, 0xbc1a7a7dbfeb47a3, 0xe138acff7a963036, 0xed860223c1557ee7,
    0x9b2491e980150ab6, 0xe7e03dd8a5b4e59e, 0xaaa3f5eac516783c, 0xfe78cc267a724180,
    0xc22519a21edfac64, 0xcdb2941933fec60f, 0xc5f485551ef38aa1, 0xa19293d250bd3335,
    0xa4d4c215a50b7afe, 0xc1155176406a5070, 0xecadaa8200e123ec, 0xbacfe629d58b2f08,
    0xded991082148cb42, 0x9a0ccbe5deaa88db, 0x9a83246f342061bb, 0xb71482842297ab05,
    0xf2407eeb997592bd, 0xb7b43d4b5c4c4bcc, 0xb339a2568221ffe7, 0xdb4b6b379446ef9e,
    0xe43c205bb5c0b2b6, 0xe8e1d141f19d6db0, 0xd19e8710a4ea1c86, 0x9704cecfa8d6d07b,
    0xb0a35716162c3f26, 0xa2a68c0cf56390ac, 0xe4a74bc601c95b46, 0xe668fff675595e56,
    0xe0ea77ebe06fabbb, 0xa8bb94f585279523, 0xbeb667b42b684f21, 0xd7b65410189e28af,
    0x85722037beffc5b9, 0xe7e7c5f773426204, 0xa5fd0cc8e060c6f4, 0xb8f91ee9065dcf95,
    0xb4047008040f8b50, 0xecb9ab6291c8cfcc, 0xe08bb9b70caad6df, 0xd6e086a301d95d56,
    0xf6a808f5f3fb9da3, 0xfa74b8a8ef86fbc5, 0xa0b6b33ba9e6381c, 0x8c78703427873dbb,
    0xc5516ea423011021, 0xb075cce8528ae7e2, 0x92e4a37979e2b13b, 0xafc9ab000ed81026,
    0xf1873f2a861a518a, 0xf885d6b35770192c, 0xd2a82f27f71f5f7e, 0xd5e7a4dd8beb2d9f,
    0xbab9e7e65dc23e0f, 0xd5fc877c0bdf5b85, 0xab428169b9f31c02, 0xb7b1351f9266d3ea,
    0xfad564914328f635, 0x9623ecb1000db9bd, 0x88d371ec6644c892, 0xd0a71270573e271c,
    0xbd200d763f9d81b4, 0x8484fd96374bf2ea, 0xe0d0810749432294, 0x8ebe9dadc88658ba,
    0xf6268c58993ae542, 0xd6cc88fed0d359c9, 0xbcaddb8d40a16690, 0x92817c6db421cbf6,
    0xac63721120a371b5, 0xd6cc137fdced0820, 0xf1c5fbaebb617bd7, 0xac35d78c765237a5,
    0xbd0a471fa9a23116, 0x943a7031b946a5ae, 0xe4e83520cb1aaebb, 0xe92a4b73246dd124,
    0xafc1e070787c4c86, 0xdfe84d42cf06286b, 0x8b29ec962e4b964b, 0x807eb5de812ede0f,
    0xa3cd71299c8b3bfd, 0x845b8031ef886f35, 0x91f5a5fa9c5515a5,
};

const Fp64 = struct {
    poly: u64,
    table: [256]u64,

    fn init(idx_in: i64) Fp64 {
        assert(idx_in >= 0);
        const idx: usize = @intCast(@mod(idx_in, @as(i64, fp64_polys.len)));
        const poly = fp64_polys[idx];
        assert(poly != 0);
        var powers: [72]u64 = undefined;
        var power: u64 = 0x8000_0000_0000_0000;
        for (&powers) |*slot| {
            slot.* = power;
            const mask: u64 = if ((power & 1) != 0) poly else 0;
            power = (power >> 1) ^ mask;
        }
        var table: [256]u64 = undefined;
        for (0..256) |j| {
            var v: u64 = 0;
            for (0..8) |k| {
                if ((j & (@as(usize, 1) << @intCast(k))) != 0) v ^= powers[71 - k];
            }
            table[j] = v;
        }
        return .{ .poly = poly, .table = table };
    }

    inline fn extend_byte(self: *const Fp64, fp: u64, b: u8) u64 {
        assert(self.poly != 0);
        const slot: u8 = @as(u8, @truncate(fp)) ^ b;
        assert(slot < self.table.len);
        return (fp >> 8) ^ self.table[slot];
    }

    fn extend_i32(self: *const Fp64, fp0: u64, val: i32) u64 {
        assert(self.poly != 0);
        var x: u32 = @bitCast(val);
        var fp = fp0;
        var k: u32 = 0;
        while (k < 4) : (k += 1) {
            fp = self.extend_byte(fp, @truncate(x));
            x >>= 8;
        }
        assert(k == 4);
        return fp;
    }

    fn extend_str(self: *const Fp64, fp0: u64, text: []const u8) u64 {
        assert(self.poly != 0);
        assert(text.len <= std.math.maxInt(i32));
        var fp = fp0;
        for (text) |c| fp = self.extend_byte(fp, c);
        return fp;
    }

    fn hash_value(self: *const Fp64, p: *ValuePool, root: ValueId) Error!i64 {
        assert(self.poly != 0);
        assert(root != none);
        var stack: std.ArrayList(ValueId) = .empty;
        defer stack.deinit(p.gpa);
        try stack.append(p.gpa, root);
        var fp = self.poly;
        var steps: u32 = 0;
        while (stack.pop()) |v| : (steps += 1) {
            if (steps >= simple_paths_max) {
                return p.fail("Value is too large to fingerprint.", .{});
            }
            fp = try self.hash_one(p, v, fp, &stack);
        }
        return @bitCast(fp);
    }

    fn hash_one(
        self: *const Fp64,
        p: *ValuePool,
        v: ValueId,
        fp0: u64,
        stack: *std.ArrayList(ValueId),
    ) Error!u64 {
        assert(self.poly != 0);
        assert(v != none);
        return switch (p.tag(v)) {
            .bool_v => self.extend_byte(
                self.extend_byte(fp0, 0),
                if (p.bool_of(v)) 't' else 'f',
            ),
            .int_v => self.extend_i32(self.extend_byte(fp0, 1), @truncate(p.int_of(v))),
            .str_v => blk: {
                const s = p.text_of(v);
                var fp = self.extend_byte(fp0, 3);
                fp = self.extend_i32(fp, @intCast(s.len));
                break :blk self.extend_str(fp, s);
            },
            .model_v => self.extend_i32(
                self.extend_byte(fp0, 21),
                @intCast(p.get(v).a),
            ),
            .tuple => try self.push_tuple(p, v, fp0, stack),
            .record, .fcn => try self.push_fcn(p, v, fp0, stack),
            else => if (ValuePool.is_set_tag(p.tag(v)))
                try self.push_set(p, v, fp0, stack)
            else
                p.fail_value("Cannot fingerprint value: ", v, ""),
        };
    }

    fn push_set(
        self: *const Fp64,
        p: *ValuePool,
        s: ValueId,
        fp0: u64,
        stack: *std.ArrayList(ValueId),
    ) Error!u64 {
        assert(s != none);
        const es = try p.elems(s);
        const n = p.get(es).n;
        var fp = self.extend_byte(fp0, 5);
        fp = self.extend_i32(fp, @intCast(n));
        var k: u32 = n;
        while (k > 0) {
            k -= 1;
            try stack.append(p.gpa, p.kid(es, k));
        }
        assert(k == 0);
        return fp;
    }

    fn push_tuple(
        self: *const Fp64,
        p: *ValuePool,
        t: ValueId,
        fp0: u64,
        stack: *std.ArrayList(ValueId),
    ) Error!u64 {
        assert(p.tag(t) == .tuple);
        const n = p.fcn_len(t);
        var fp = self.extend_byte(fp0, 9);
        fp = self.extend_i32(fp, @intCast(n));
        var k: u32 = n;
        while (k > 0) {
            k -= 1;
            try stack.append(p.gpa, p.fcn_val_at(t, k));
            try stack.append(p.gpa, try p.mk_int(@as(i64, k) + 1));
        }
        assert(k == 0);
        return fp;
    }

    fn push_fcn(
        self: *const Fp64,
        p: *ValuePool,
        f: ValueId,
        fp0: u64,
        stack: *std.ArrayList(ValueId),
    ) Error!u64 {
        assert(p.tag(f) == .record or p.tag(f) == .fcn);
        const n = p.fcn_len(f);
        var fp = self.extend_byte(fp0, 9);
        fp = self.extend_i32(fp, @intCast(n));
        var k: u32 = n;
        while (k > 0) {
            k -= 1;
            try stack.append(p.gpa, p.fcn_val_at(f, k));
            try stack.append(p.gpa, try p.fcn_dom_at(f, k));
        }
        assert(k == 0);
        return fp;
    }
};

pub const DiGraphSets = struct {
    nodes: ValueId,
    edges: ValueId,
};

/// Validates `G` (`[node |-> ..., edge |-> ...]`) and returns normalized node and edge sets.
pub fn dot_di_graph_init(p: *ValuePool, g: ValueId) Error!DiGraphSets {
    assert(p.consistent());
    assert(g != none);
    if (!p.is_fcn_like(g)) {
        return p.fail_value("An DiGraph must be a record. Value given: ", g, "");
    }
    const nv = try field(p, g, "node") orelse return p.fail_value(
        "A DiGraph record lacks field 'node': ",
        g,
        "",
    );
    const ev = try field(p, g, "edge") orelse return p.fail_value(
        "A DiGraph record lacks field 'edge': ",
        g,
        "",
    );
    const nodes = try p.elems(try stdlib.set_arg(p, nv, "DotDiGraph", 0));
    const edges = try p.elems(try stdlib.set_arg(p, ev, "DotDiGraph", 0));
    return .{ .nodes = nodes, .edges = edges };
}

/// Formats `GraphViz!DotDiGraph(G, vl, el)` matching `tlc2.overrides.GraphViz.dotDiGraph`.
pub fn dot_di_graph_format(
    ctx: *Ctx,
    nodes: ValueId,
    edges: ValueId,
    labels: []const ValueId,
) Error!ValueId {
    const p = ctx.pool;
    assert(p.consistent());
    const n_nodes = p.get(nodes).n;
    const n_edges = p.get(edges).n;
    assert(labels.len == n_nodes + n_edges);
    const hasher = Fp64.init(ctx.config.fingerprint);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(p.gpa);
    try out.appendSlice(p.gpa, "digraph MyGraph {");
    var i: u32 = 0;
    while (i < n_nodes) : (i += 1) {
        const node_fp = try hasher.hash_value(p, p.kid(nodes, i));
        try out.print(p.gpa, "{d}[label=", .{node_fp});
        try p.format_value(labels[i], &out);
        try out.appendSlice(p.gpa, "];");
    }
    var j: u32 = 0;
    while (j < n_edges) : (j += 1) {
        const e = p.kid(edges, j);
        if (p.tag(e) != .tuple or p.fcn_len(e) < 2) {
            return p.fail_value("DotDiGraph edge must be a tuple of length >= 2: ", e, "");
        }
        const from_fp = try hasher.hash_value(p, p.kid(e, 0));
        const to_fp = try hasher.hash_value(p, p.kid(e, 1));
        try out.print(p.gpa, "{d}->{d}[label=", .{ from_fp, to_fp });
        try p.format_value(labels[n_nodes + j], &out);
        try out.appendSlice(p.gpa, "];");
    }
    try out.append(p.gpa, '}');
    return p.mk_str_text(out.items);
}
