//! Cache constants, public entry/option types, and digest helpers for `cache.zig`.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const Blake3 = std.crypto.hash.Blake3;
const disk_store_codec = @import("disk_store_codec.zig");
const eval = @import("eval.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;

pub const is_wasm = builtin.target.os.tag == .freestanding;
pub const max_cache_path_bytes: usize = if (is_wasm) 4096 else std.fs.max_path_bytes;

pub const Error = error{OutOfMemory};
pub const Digest = [Blake3.digest_length]u8;

pub const cache_magic: [8]u8 = "TGRC0001".*;
pub const cache_format_version: u32 = 2;
pub const default_build_version: []const u8 = "tiger-tla-v0.12.1-cache-v2";

pub const envelope_header_len: usize = 64;
pub const envelope_footer_len: usize = Blake3.digest_length;
pub const envelope_overhead: usize = envelope_header_len + envelope_footer_len;
pub const max_cache_file_bytes: usize = 512 * 1024 * 1024;
pub const max_text_field_len: usize = 16 * 1024 * 1024;
pub const max_var_count: usize = 65_535;
pub const max_state_count: usize = 1 << 28;
pub const ast_walk_cap: usize = 1 << 22;

comptime {
    assert(Blake3.digest_length == 32);
    assert(envelope_header_len == 64);
    assert(envelope_footer_len == 32);
    assert(envelope_overhead == 96);
    assert(cache_format_version == 2);
}

// ==================================================================== Public Types

pub const EntryKind = enum(u32) {
    stage1 = 1,
    stage2 = 2,
    /// Marker: one invariant (by closure digest) holds on one Stage 2 state space.
    verified = 3,
};

pub const MissReason = enum(u8) {
    not_found,
    disabled_wasm,
    corrupt_magic,
    corrupt_version,
    corrupt_kind,
    corrupt_truncated,
    corrupt_checksum,
    corrupt_key_mismatch,
    corrupt_payload,
    io_error,
};

pub const WriteStatus = enum(u8) {
    written,
    disabled_wasm,
    io_error,
};

pub const ModuleSlice = struct {
    name: []const u8,
    bytes: []const u8,
};

pub const SemanticsOptions = struct {
    workers: u32 = 1,
    check_deadlock: bool = true,
    symmetry: bool = false,
    auto_symmetry: bool = false,
    por: bool = false,
    liveness: bool = false,
    symbolic: bool = false,
    symbolic_depth: u32 = 32,
    dfid_depth: u32 = 0,
    apply_view: bool = false,
    exact_keys: bool = false,
    continue_on_error: bool = false,
    max_set_size: u64 = 0,
    tier_mode: types.TierMode = .auto,
    fp_index: u8 = 0,
    sim_seed_set: bool = false,
    sim_seed: u64 = 0,
    sim_aril: u64 = 0,

    pub fn from_check_options(
        opts: types.CheckOptions,
        has_symmetry: bool,
        has_liveness: bool,
    ) SemanticsOptions {
        assert(opts.workers >= 1);
        assert(opts.symbolic_depth <= std.math.maxInt(u32));
        return .{
            .workers = opts.workers,
            .check_deadlock = opts.check_deadlock,
            .symmetry = has_symmetry,
            .auto_symmetry = opts.auto_symmetry,
            .por = opts.por,
            .liveness = has_liveness,
            .symbolic = opts.symbolic,
            .symbolic_depth = opts.symbolic_depth,
            .dfid_depth = opts.dfid_depth,
            .apply_view = opts.apply_view,
            .exact_keys = opts.exact_keys,
            .continue_on_error = opts.continue_on_error,
            .max_set_size = opts.max_set_size,
            .tier_mode = opts.tier_mode,
            .fp_index = opts.fp_index,
            .sim_seed_set = opts.sim_seed_set,
            .sim_seed = opts.sim_seed,
            .sim_aril = opts.sim_aril,
        };
    }
};

pub const KeyInput = struct {
    build_version: []const u8 = default_build_version,
    modules: []const ModuleSlice,
    cfg_bytes: ?[]const u8 = null,
    options: SemanticsOptions = .{},
    extra_invariant_clauses: []const []const u8 = &.{},
};

pub const CacheKeys = struct {
    stage1: Digest,
    stage2: Digest,
    invariants: Digest,
};

pub const MissKeys = struct {
    stage2: Digest = @splat(0),
    invariants: Digest = @splat(0),
    inv_digests: []InvariantDigest = &.{},

    pub fn deinit(self: *MissKeys, gpa: Allocator) void {
        assert(self.inv_digests.len <= std.math.maxInt(u32));
        assert(self.invariants.len == 32);
        free_invariant_digests(gpa, self.inv_digests);
        self.* = .{};
    }
};

pub const Stage1Entry = struct {
    status: types.CheckStatus = .ok,
    generated: u64 = 0,
    distinct: u64 = 0,
    queue: u64 = 0,
    depth: u32 = 0,
    init_generated: u64 = 0,
    init_distinct: u64 = 0,
    loop_to: ?i64 = null,
    outdegree: types.OutdegreeStats = .{},
    used_bitpack: bool = false,
    eval_code: u16 = 0,
    fault: types.EvalFault = .{},
    eval_nested: bool = false,
    initial_violation: bool = false,
    safety_temporal: bool = false,
    por_active: bool = false,
    por_components: u16 = 0,
    por_invisible: u16 = 0,
    por_ample_commits: u64 = 0,
    symbolic_active: bool = false,
    symbolic_proved: bool = false,
    symbolic_k: u32 = 0,
    auto_sym_active: bool = false,
    auto_sym_blocks: u16 = 0,
    auto_sym_elems: u16 = 0,
    violated_name: ?[]const u8 = null,
    message: ?[]const u8 = null,
    trace_summary: ?[]const u8 = null,
    invariants_hash: Digest = @splat(0),

    pub fn from_check_result(
        gpa: Allocator,
        r: *const types.CheckResult,
        invariants_hash: Digest,
    ) Error!Stage1Entry {
        assert(r.distinct <= r.generated or r.generated == 0);
        assert(r.init_distinct <= r.init_generated or r.init_generated == 0);
        assert(r.loop_to == null or r.loop_to.? >= -1);
        assert(r.outdegree.min <= r.outdegree.max);
        var out: Stage1Entry = .{
            .status = r.status,
            .generated = r.generated,
            .distinct = r.distinct,
            .queue = r.queue,
            .depth = r.depth,
            .init_generated = r.init_generated,
            .init_distinct = r.init_distinct,
            .loop_to = r.loop_to,
            .outdegree = r.outdegree,
            .used_bitpack = r.used_bitpack,
            .eval_code = r.eval_code,
            .fault = r.fault,
            .eval_nested = r.eval_nested,
            .initial_violation = r.initial_violation,
            .safety_temporal = r.safety_temporal,
            .por_active = r.por_active,
            .por_components = r.por_components,
            .por_invisible = r.por_invisible,
            .por_ample_commits = r.por_ample_commits,
            .symbolic_active = r.symbolic_active,
            .symbolic_proved = r.symbolic_proved,
            .symbolic_k = r.symbolic_k,
            .auto_sym_active = r.auto_sym_active,
            .auto_sym_blocks = r.auto_sym_blocks,
            .auto_sym_elems = r.auto_sym_elems,
            .invariants_hash = invariants_hash,
        };
        errdefer out.deinit(gpa);
        if (r.violated_name) |s| out.violated_name = try gpa.dupe(u8, s);
        if (r.message) |s| out.message = try gpa.dupe(u8, s);
        if (r.trace_text) |s| out.trace_summary = try gpa.dupe(u8, s);
        return out;
    }

    pub fn to_check_result(self: *const Stage1Entry, gpa: Allocator) Error!types.CheckResult {
        assert(self.distinct <= self.generated or self.generated == 0);
        assert(self.init_distinct <= self.init_generated or self.init_generated == 0);
        assert(self.loop_to == null or self.loop_to.? >= -1);
        assert(self.outdegree.min <= self.outdegree.max);
        var r: types.CheckResult = .{
            .status = self.status,
            .generated = self.generated,
            .distinct = self.distinct,
            .queue = self.queue,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .loop_to = self.loop_to,
            .outdegree = self.outdegree,
            .used_bitpack = self.used_bitpack,
            .eval_code = self.eval_code,
            .fault = self.fault,
            .eval_nested = self.eval_nested,
            .initial_violation = self.initial_violation,
            .safety_temporal = self.safety_temporal,
            .por_active = self.por_active,
            .por_components = self.por_components,
            .por_invisible = self.por_invisible,
            .por_ample_commits = self.por_ample_commits,
            .symbolic_active = self.symbolic_active,
            .symbolic_proved = self.symbolic_proved,
            .symbolic_k = self.symbolic_k,
            .auto_sym_active = self.auto_sym_active,
            .auto_sym_blocks = self.auto_sym_blocks,
            .auto_sym_elems = self.auto_sym_elems,
        };
        errdefer r.deinit(gpa);
        if (self.violated_name) |s| r.violated_name = try gpa.dupe(u8, s);
        if (self.message) |s| r.message = try gpa.dupe(u8, s);
        if (self.trace_summary) |s| r.trace_text = try gpa.dupe(u8, s);
        return r;
    }

    pub fn deinit(self: *Stage1Entry, gpa: Allocator) void {
        assert(self.distinct <= self.generated or self.generated == 0);
        assert(self.init_distinct <= self.init_generated or self.init_generated == 0);
        if (self.violated_name) |s| gpa.free(s);
        if (self.message) |s| gpa.free(s);
        if (self.trace_summary) |s| gpa.free(s);
        self.* = .{};
    }
};

pub const Stage2Meta = struct {
    generated: u64 = 0,
    distinct: u64 = 0,
    depth: u32 = 0,
    init_generated: u64 = 0,
    init_distinct: u64 = 0,
    outdegree: types.OutdegreeStats = .{},

    /// The passing verdict of the run that produced the cached state space.
    pub fn ok_result(self: Stage2Meta) types.CheckResult {
        assert(self.distinct >= self.init_distinct);
        assert(self.generated >= self.init_generated);
        return .{
            .status = .ok,
            .generated = self.generated,
            .distinct = self.distinct,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .outdegree = self.outdegree,
            .used_bitpack = false,
        };
    }
};

/// `packed_kind == 0`: `encoded_rows` holds `disk_store` value rows (interpreted re-check).
/// Otherwise `encoded_rows` holds `state_count` raw bitpack words of word kind
/// `packed_kind - 1`, encoded by the layout whose digest is `layout_digest`.
pub const Stage2Entry = struct {
    meta: Stage2Meta = .{},
    var_count: u32 = 0,
    state_count: u32 = 0,
    var_names: [][]const u8 = &.{},
    state_depths: []u32 = &.{},
    encoded_rows: []u8 = &.{},
    packed_kind: u8 = 0,
    layout_digest: Digest = @splat(0),

    pub fn from_rows(
        gpa: Allocator,
        env: *const ModelEnv,
        meta: Stage2Meta,
        rows: []const ValueId,
        state_depths: []const u32,
    ) Error!?Stage2Entry {
        const n = env.var_count();
        assert(n <= max_var_count);
        assert(if (n == 0) rows.len == 0 else rows.len % n == 0);
        const count: u32 = if (n == 0) 0 else @intCast(rows.len / n);
        assert(state_depths.len == 0 or state_depths.len == count);
        var names = try gpa.alloc([]const u8, n);
        var filled: usize = 0;
        var depths: []u32 = &.{};
        var buf: std.ArrayList(u8) = .empty;
        var ok = false;
        defer if (!ok) {
            buf.deinit(gpa);
            if (depths.len > 0) gpa.free(depths);
            for (names[0..filled]) |s| gpa.free(s);
            if (names.len > 0) gpa.free(names);
        };
        for (env.vars.items, 0..) |sid, idx| {
            names[idx] = try gpa.dupe(u8, env.name_text(sid));
            filled = idx + 1;
        }
        depths = if (state_depths.len > 0)
            try gpa.dupe(u32, state_depths)
        else
            try gpa.alloc(u32, 0);
        var scratch: disk_store_codec.CodecScratch = .{};
        defer scratch.deinit(gpa);
        var s: usize = 0;
        while (s < count) : (s += 1) {
            const row = rows[s * n ..][0..n];
            disk_store_codec.encode_row_scratch(
                gpa,
                &env.pool,
                row,
                &buf,
                &scratch,
                null,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return null,
            };
            if (buf.items.len > 256 * 1024 * 1024) return null;
        }
        const encoded = try buf.toOwnedSlice(gpa);
        ok = true;
        return .{
            .meta = meta,
            .var_count = n,
            .state_count = count,
            .var_names = names,
            .state_depths = depths,
            .encoded_rows = encoded,
        };
    }

    pub fn deinit(self: *Stage2Entry, gpa: Allocator) void {
        assert(self.var_names.len == self.var_count);
        assert(self.state_depths.len == 0 or self.state_depths.len == self.state_count);
        for (self.var_names) |s| gpa.free(s);
        if (self.var_names.len > 0) gpa.free(self.var_names);
        if (self.state_depths.len > 0) gpa.free(self.state_depths);
        if (self.encoded_rows.len > 0) gpa.free(self.encoded_rows);
        self.* = .{};
    }
};

pub const Stage1Lookup = union(enum) {
    hit: Stage1Entry,
    miss: MissReason,
};

pub const Stage2Lookup = union(enum) {
    hit: Stage2Entry,
    miss: MissReason,
};

pub const EnvelopeResult = union(enum) {
    ok: struct {
        generation: u64,
        payload: []const u8,
    },
    miss: MissReason,
};

pub const PruneStats = struct {
    entries_removed: u32 = 0,
    bytes_removed: u64 = 0,
    entries_remaining: u32 = 0,
    bytes_remaining: u64 = 0,
};

// ==================================================================== Digest Helpers

pub fn digest_hex(digest: Digest, buf: *[64]u8) []const u8 {
    assert(buf.len == 64);
    const digits = "0123456789abcdef";
    for (digest, 0..) |b, i| {
        buf[i * 2] = digits[b >> 4];
        buf[i * 2 + 1] = digits[b & 0x0f];
    }
    assert(buf[0] != 0);
    return buf[0..64];
}

pub fn digest_eql(a: Digest, b: Digest) bool {
    assert(a.len == 32);
    assert(b.len == 32);
    return std.mem.eql(u8, &a, &b);
}

pub fn entry_filename(buf: *[80]u8, kind: EntryKind, key: Digest) []const u8 {
    assert(buf.len == 80);
    var hex_buf: [64]u8 = undefined;
    const hex = digest_hex(key, &hex_buf);
    const prefix: []const u8 = switch (kind) {
        .stage1 => "s1_",
        .stage2 => "s2_",
        .verified => "vf_",
    };
    const name = std.fmt.bufPrint(buf, "{s}{s}.tgrc", .{ prefix, hex }) catch unreachable;
    assert(name.len == 72);
    return name;
}

/// Closure digest of one `INVARIANT` (its name and every definition reachable from it by name,
/// plus module headers). Paired with a Stage 2 key it identifies an already-verified check.
pub const InvariantDigest = struct {
    name: []const u8,
    digest: Digest,
};

pub fn free_invariant_digests(gpa: Allocator, ds: []InvariantDigest) void {
    assert(ds.len <= std.math.maxInt(u32));
    for (ds) |d| {
        assert(d.name.len > 0);
        gpa.free(d.name);
    }
    gpa.free(ds);
}
