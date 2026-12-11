//! Content-addressed BLAKE3 two-stage model-checking cache (Issue #12).
//!
//! Zero external dependencies (`std.crypto.hash.Blake3`), strictly iterative
//! (zero runtime recursion), and `wasm32-freestanding` safe (filesystem I/O is
//! compiled out on freestanding, returning clean `.miss` / `.disabled_wasm`
//! while key hashing, binary codecs, and Stage 2 in-memory invariant re-checking
//! remain fully functional).
//!
//! Two-stage design:
//!   - Stage 1 (Result Cache): keyed by build identity/version, canonical sorted
//!     resolved modules, `.cfg`, and all semantics-affecting options. Returns the
//!     serialized `types.CheckResult` in O(1) without running BFS.
//!   - Stage 2 (State-Space Cache): keyed ONLY by state-space-affecting inputs
//!     (`Init`/`Next`/`SPECIFICATION`/`CONSTRAINT`/`ACTION_CONSTRAINT`/`VIEW`/
//!     `SYMMETRY`/constants/state-space AST closure), excluding `INVARIANT` and
//!     `PROPERTY` clauses. Editing invariants misses Stage 1, hits Stage 2, and
//!     re-evaluates the new invariants directly over cached state rows without
//!     re-running BFS.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Blake3 = std.crypto.hash.Blake3;
const types = @import("types.zig");
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const disk_store = @import("disk_store.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ModelEnv = eval.ModelEnv;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const invalid = intern.invalid_id;

pub const is_wasm = builtin.os.tag == .freestanding;
const max_cache_path_bytes: usize = if (is_wasm) 4096 else std.fs.max_path_bytes;

pub const Error = error{OutOfMemory};
pub const Digest = [Blake3.digest_length]u8;

pub const cache_magic: [8]u8 = "TGRC0001".*;
pub const cache_format_version: u32 = 1;
pub const default_build_version: []const u8 = "tiger-tla-v0.11.1-cache-v2";

const envelope_header_len: usize = 64;
const envelope_footer_len: usize = Blake3.digest_length;
const envelope_overhead: usize = envelope_header_len + envelope_footer_len;
const max_cache_file_bytes: usize = 512 * 1024 * 1024;
const max_text_field_len: usize = 16 * 1024 * 1024;
const max_var_count: usize = 65_535;
const max_state_count: usize = 1 << 28;
const ast_walk_cap: usize = 1 << 22;

var write_generation: std.atomic.Value(u64) = .init(1);

comptime {
    assert(Blake3.digest_length == 32);
    assert(envelope_header_len == 64);
    assert(envelope_footer_len == 32);
    assert(envelope_overhead == 96);
    assert(cache_format_version == 1);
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
    stage2: Digest = [_]u8{0} ** 32,
    invariants: Digest = [_]u8{0} ** 32,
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
    invariants_hash: Digest = [_]u8{0} ** 32,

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
            .used_bitpack = true,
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
    layout_digest: Digest = [_]u8{0} ** 32,

    /// Takes ownership of `words` (raw packed state bytes).
    pub fn from_packed(
        gpa: Allocator,
        env: *const ModelEnv,
        meta: Stage2Meta,
        packed_kind: u8,
        layout_digest: Digest,
        words: []u8,
        count: u32,
    ) Error!Stage2Entry {
        assert(packed_kind >= 1);
        assert(count == 0 or words.len % count == 0);
        const n = env.var_count();
        var names = try gpa.alloc([]const u8, n);
        var filled: usize = 0;
        errdefer {
            for (names[0..filled]) |nm| gpa.free(nm);
            gpa.free(names);
        }
        for (env.vars.items, 0..) |sid, idx| {
            names[idx] = try gpa.dupe(u8, env.name_text(sid));
            filled = idx + 1;
        }
        return .{
            .meta = meta,
            .var_count = n,
            .state_count = count,
            .var_names = names,
            .encoded_rows = words,
            .packed_kind = packed_kind,
            .layout_digest = layout_digest,
        };
    }

    pub fn from_rows(
        gpa: Allocator,
        env: *const ModelEnv,
        meta: Stage2Meta,
        rows: []const ValueId,
        state_depths: []const u32,
    ) Error!Stage2Entry {
        const n = env.var_count();
        assert(n <= max_var_count);
        assert(if (n == 0) rows.len == 0 else rows.len % n == 0);
        const count: u32 = if (n == 0) 0 else @intCast(rows.len / n);
        assert(state_depths.len == 0 or state_depths.len == count);
        var names = try gpa.alloc([]const u8, n);
        var filled: usize = 0;
        errdefer {
            for (names[0..filled]) |s| gpa.free(s);
            gpa.free(names);
        }
        for (env.vars.items, 0..) |sid, idx| {
            names[idx] = try gpa.dupe(u8, env.name_text(sid));
            filled = idx + 1;
        }
        const depths = if (state_depths.len > 0)
            try gpa.dupe(u32, state_depths)
        else
            try gpa.alloc(u32, 0);
        errdefer if (depths.len > 0) gpa.free(depths);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(gpa);
        var s: usize = 0;
        while (s < count) : (s += 1) {
            const row = rows[s * n ..][0..n];
            disk_store.encode_row(gpa, &env.pool, row, &buf) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
        }
        return .{
            .meta = meta,
            .var_count = n,
            .state_count = count,
            .var_names = names,
            .state_depths = depths,
            .encoded_rows = try buf.toOwnedSlice(gpa),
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

// ==================================================================== Canonical BLAKE3 Keys

fn hash_u8(h: *Blake3, v: u8) void {
    assert(@sizeOf(u8) == 1);
    const b = [1]u8{v};
    h.update(&b);
    assert(b[0] == v);
}

fn hash_u32(h: *Blake3, v: u32) void {
    assert(@sizeOf(u32) == 4);
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    h.update(&b);
    assert(std.mem.readInt(u32, &b, .little) == v);
}

fn hash_u64(h: *Blake3, v: u64) void {
    assert(@sizeOf(u64) == 8);
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    h.update(&b);
    assert(std.mem.readInt(u64, &b, .little) == v);
}

fn hash_i64(h: *Blake3, v: i64) void {
    assert(@sizeOf(i64) == 8);
    assert(@bitSizeOf(i64) == 64);
    hash_u64(h, @bitCast(v));
}

fn hash_bytes(h: *Blake3, bytes: []const u8) void {
    assert(bytes.len <= std.math.maxInt(u64));
    hash_u64(h, bytes.len);
    h.update(bytes);
    assert(bytes.len <= std.math.maxInt(u64));
}

fn less_mod_slice(_: void, a: ModuleSlice, b: ModuleSlice) bool {
    assert(a.name.len <= std.math.maxInt(u32));
    assert(b.name.len <= std.math.maxInt(u32));
    const ord = std.mem.order(u8, a.name, b.name);
    if (ord != .eq) return ord == .lt;
    return std.mem.order(u8, a.bytes, b.bytes) == .lt;
}

fn less_bytes(_: void, a: []const u8, b: []const u8) bool {
    assert(a.len <= std.math.maxInt(u32));
    assert(b.len <= std.math.maxInt(u32));
    return std.mem.order(u8, a, b) == .lt;
}

fn sorted_modules(gpa: Allocator, mods: []const ModuleSlice) Error![]ModuleSlice {
    assert(mods.len <= std.math.maxInt(u32));
    const copy = try gpa.dupe(ModuleSlice, mods);
    std.mem.sort(ModuleSlice, copy, {}, less_mod_slice);
    assert(copy.len == mods.len);
    return copy;
}

/// Computes Stage 1, Stage 2, and normalized invariant digests in one parse.
pub fn compute_keys(gpa: Allocator, input: *const KeyInput) Error!CacheKeys {
    assert(input.build_version.len > 0);
    assert(input.modules.len <= std.math.maxInt(u32));
    const mods = try sorted_modules(gpa, input.modules);
    defer gpa.free(mods);
    const stage1 = try compute_stage1_with_mods(gpa, input, mods);
    var parsed = try ParsedBundle.parse(gpa, mods, input.cfg_bytes);
    defer parsed.deinit(gpa);
    return .{
        .stage1 = stage1,
        .stage2 = try compute_stage2_with_bundle(gpa, input, mods, &parsed),
        .invariants = try compute_invariants_with_bundle(gpa, input, &parsed),
    };
}

/// Computes Stage 2 / invariant keys after a Stage 1 miss using a single bundle parse.
pub fn compute_miss_keys(
    gpa: Allocator,
    input: *const KeyInput,
    need_stage2: bool,
) Error!MissKeys {
    assert(input.build_version.len > 0);
    assert(input.modules.len <= std.math.maxInt(u32));
    const mods = try sorted_modules(gpa, input.modules);
    defer gpa.free(mods);
    var parsed = try ParsedBundle.parse(gpa, mods, input.cfg_bytes);
    defer parsed.deinit(gpa);
    const invariants = try compute_invariants_with_bundle(gpa, input, &parsed);
    if (!need_stage2) return .{ .invariants = invariants };
    const stage2 = try compute_stage2_with_bundle(gpa, input, mods, &parsed);
    const inv_digests = try compute_invariant_digests_with_bundle(gpa, input, &parsed);
    return .{ .stage2 = stage2, .invariants = invariants, .inv_digests = inv_digests };
}

/// Stage 1 Result Key: hashes build identity/version, canonical sorted module
/// bytes, raw `.cfg` bytes, extra invariant clauses, and ALL semantics-affecting
/// checker options (`workers`, `check_deadlock`, `symmetry`, `por`, `liveness`,
/// `symbolic`, `fp_index`, `sim_seed`, `sim_aril`, etc.).
pub fn compute_stage1_key(gpa: Allocator, input: *const KeyInput) Error!Digest {
    assert(input.build_version.len > 0);
    assert(input.options.workers >= 1);
    const mods = try sorted_modules(gpa, input.modules);
    defer gpa.free(mods);
    return compute_stage1_with_mods(gpa, input, mods);
}

fn compute_stage1_with_mods(
    gpa: Allocator,
    input: *const KeyInput,
    mods: []const ModuleSlice,
) Error!Digest {
    assert(input.build_version.len > 0);
    assert(input.options.workers >= 1);
    var h = Blake3.init(.{});
    hash_bytes(&h, "tiger-tla:cache:stage1:v2");
    hash_u32(&h, cache_format_version);
    hash_bytes(&h, input.build_version);
    hash_u32(&h, @intCast(mods.len));
    for (mods) |m| {
        hash_bytes(&h, m.name);
        hash_bytes(&h, m.bytes);
    }
    if (input.cfg_bytes) |cfg| {
        hash_u8(&h, 1);
        hash_bytes(&h, cfg);
    } else {
        hash_u8(&h, 0);
    }
    try hash_sorted_clauses(gpa, &h, input.extra_invariant_clauses);
    hash_stage1_options(&h, input.options);
    var out: Digest = undefined;
    h.final(&out);
    return out;
}

fn hash_stage1_options(h: *Blake3, o: SemanticsOptions) void {
    assert(o.workers >= 1);
    assert(@intFromEnum(o.tier_mode) <= 3);
    hash_u32(h, o.workers);
    hash_u8(h, @intFromBool(o.check_deadlock));
    hash_u8(h, @intFromBool(o.symmetry));
    hash_u8(h, @intFromBool(o.auto_symmetry));
    hash_u8(h, @intFromBool(o.por));
    hash_u8(h, @intFromBool(o.liveness));
    hash_u8(h, @intFromBool(o.symbolic));
    hash_u32(h, o.symbolic_depth);
    hash_u32(h, o.dfid_depth);
    hash_u8(h, @intFromBool(o.apply_view));
    hash_u8(h, @intFromBool(o.exact_keys));
    hash_u8(h, @intFromBool(o.continue_on_error));
    hash_u64(h, o.max_set_size);
    hash_u8(h, @intFromEnum(o.tier_mode));
    hash_u8(h, o.fp_index);
    hash_u8(h, @intFromBool(o.sim_seed_set));
    hash_u64(h, o.sim_seed);
    hash_u64(h, o.sim_aril);
}

fn hash_stage2_options(h: *Blake3, o: SemanticsOptions) void {
    assert(o.workers >= 1);
    assert(@intFromEnum(o.tier_mode) <= 3);
    hash_u32(h, o.workers);
    hash_u8(h, @intFromBool(o.check_deadlock));
    hash_u8(h, @intFromBool(o.symmetry));
    hash_u8(h, @intFromBool(o.auto_symmetry));
    hash_u8(h, @intFromBool(o.por));
    hash_u32(h, o.dfid_depth);
    hash_u8(h, @intFromBool(o.apply_view));
    hash_u8(h, @intFromBool(o.exact_keys));
    hash_u64(h, o.max_set_size);
    hash_u8(h, o.fp_index);
    hash_u8(h, @intFromBool(o.sim_seed_set));
    hash_u64(h, o.sim_seed);
    hash_u64(h, o.sim_aril);
}

fn hash_sorted_clauses(gpa: Allocator, h: *Blake3, clauses: []const []const u8) Error!void {
    assert(clauses.len <= std.math.maxInt(u32));
    const sorted = try gpa.dupe([]const u8, clauses);
    defer gpa.free(sorted);
    std.mem.sort([]const u8, sorted, {}, less_bytes);
    hash_u32(h, @intCast(sorted.len));
    for (sorted) |c| hash_bytes(h, std.mem.trim(u8, c, " \t\r\n"));
    assert(sorted.len == clauses.len);
}

/// Stage 2 State-Space Key: hashes ONLY `Init`/`Next`/`SPECIFICATION`/
/// `CONSTRAINT`/`ACTION_CONSTRAINT`/`VIEW`/`SYMMETRY`/constants and the
/// transitive state-space AST closure of the sorted modules (excluding
/// `INVARIANT` and `PROPERTY` lists and invariant-only definitions so editing
/// invariants hits Stage 2).
pub fn compute_stage2_key(gpa: Allocator, input: *const KeyInput) Error!Digest {
    assert(input.build_version.len > 0);
    assert(input.modules.len <= std.math.maxInt(u32));
    const mods = try sorted_modules(gpa, input.modules);
    defer gpa.free(mods);
    var parsed = try ParsedBundle.parse(gpa, mods, input.cfg_bytes);
    defer parsed.deinit(gpa);
    return compute_stage2_with_bundle(gpa, input, mods, &parsed);
}

fn compute_stage2_with_bundle(
    gpa: Allocator,
    input: *const KeyInput,
    mods: []const ModuleSlice,
    parsed: *const ParsedBundle,
) Error!Digest {
    assert(input.build_version.len > 0);
    assert(mods.len <= std.math.maxInt(u32));
    var h = Blake3.init(.{});
    hash_bytes(&h, "tiger-tla:cache:stage2:v4");
    hash_u32(&h, cache_format_version);
    hash_bytes(&h, input.build_version);
    hash_stage2_options(&h, input.options);

    if (!parsed.usable) {
        hash_u8(&h, 0);
        hash_u32(&h, @intCast(mods.len));
        for (mods) |m| {
            hash_bytes(&h, m.name);
            hash_bytes(&h, m.bytes);
        }
        if (input.cfg_bytes) |cfg| hash_bytes(&h, cfg);
    } else {
        hash_u8(&h, 1);
        try parsed.hash_state_space_cfg(gpa, &h);
        try parsed.hash_state_space_modules(gpa, &h);
    }
    var out: Digest = undefined;
    h.final(&out);
    return out;
}

/// Computes a canonical digest of the normalized `INVARIANT` and `PROPERTY`
/// clauses (names + AST bodies when available + `extra_invariant_clauses`).
pub fn compute_invariants_hash(gpa: Allocator, input: *const KeyInput) Error!Digest {
    assert(input.build_version.len > 0);
    assert(input.modules.len <= std.math.maxInt(u32));
    const mods = try sorted_modules(gpa, input.modules);
    defer gpa.free(mods);
    var parsed = try ParsedBundle.parse(gpa, mods, input.cfg_bytes);
    defer parsed.deinit(gpa);
    return compute_invariants_with_bundle(gpa, input, &parsed);
}

fn compute_invariants_with_bundle(
    gpa: Allocator,
    input: *const KeyInput,
    parsed: *const ParsedBundle,
) Error!Digest {
    assert(input.build_version.len > 0);
    assert(input.modules.len <= std.math.maxInt(u32));
    var h = Blake3.init(.{});
    hash_bytes(&h, "tiger-tla:cache:invariants:v1");
    try hash_sorted_clauses(gpa, &h, input.extra_invariant_clauses);
    if (parsed.usable) {
        try parsed.hash_invariant_clauses(gpa, &h);
    } else if (input.cfg_bytes) |cfg| {
        hash_bytes(&h, cfg);
    }
    var out: Digest = undefined;
    h.final(&out);
    return out;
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

/// One digest per distinct cfg `INVARIANT` name; empty when the bundle does not parse.
pub fn compute_invariant_digests(gpa: Allocator, input: *const KeyInput) Error![]InvariantDigest {
    assert(input.build_version.len > 0);
    assert(input.modules.len <= std.math.maxInt(u32));
    const mods = try sorted_modules(gpa, input.modules);
    defer gpa.free(mods);
    var parsed = try ParsedBundle.parse(gpa, mods, input.cfg_bytes);
    defer parsed.deinit(gpa);
    return compute_invariant_digests_with_bundle(gpa, input, &parsed);
}

fn compute_invariant_digests_with_bundle(
    gpa: Allocator,
    input: *const KeyInput,
    parsed: *const ParsedBundle,
) Error![]InvariantDigest {
    assert(input.build_version.len > 0);
    assert(input.modules.len <= std.math.maxInt(u32));
    var out: std.ArrayList(InvariantDigest) = .empty;
    errdefer {
        for (out.items) |d| gpa.free(d.name);
        out.deinit(gpa);
    }
    if (!parsed.usable) return out.toOwnedSlice(gpa);
    for (parsed.cfg.invariants.items) |sid| {
        const name = parsed.text_of(sid);
        if (name.len == 0) continue;
        var dup = false;
        for (out.items) |d| dup = dup or std.mem.eql(u8, d.name, name);
        if (dup) continue;
        var h = Blake3.init(.{});
        hash_bytes(&h, "tiger-tla:cache:invariant:v2");
        hash_bytes(&h, input.build_version);
        try parsed.hash_invariant_closure(gpa, &h, sid);
        var digest: Digest = undefined;
        h.final(&digest);
        const owned = try gpa.dupe(u8, name);
        errdefer gpa.free(owned);
        try out.append(gpa, .{ .name = owned, .digest = digest });
    }
    return out.toOwnedSlice(gpa);
}

fn verified_key(stage2_key: Digest, inv: Digest) Digest {
    var h = Blake3.init(.{});
    hash_bytes(&h, "tiger-tla:cache:verified:v1");
    h.update(&stage2_key);
    h.update(&inv);
    var out: Digest = undefined;
    h.final(&out);
    assert(!std.mem.eql(u8, &out, &stage2_key));
    assert(!std.mem.eql(u8, &out, &inv));
    return out;
}

pub fn put_verified(
    gpa: Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    stage2_key: Digest,
    inv: Digest,
) Error!WriteStatus {
    assert(dir_path.len > 0);
    assert(dir_path.len <= max_cache_path_bytes);
    if (comptime is_wasm) return .disabled_wasm;
    const key = verified_key(stage2_key, inv);
    return write_atomic_framed(gpa, io_opt, dir_path, .verified, key, "ok");
}

pub fn has_verified(
    gpa: Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    stage2_key: Digest,
    inv: Digest,
) Error!bool {
    assert(dir_path.len > 0);
    assert(dir_path.len <= max_cache_path_bytes);
    if (comptime is_wasm) return false;
    const key = verified_key(stage2_key, inv);
    var reason: MissReason = .not_found;
    const raw = (try read_raw_entry(gpa, io_opt, dir_path, .verified, key, &reason)) orelse
        return false;
    defer gpa.free(raw);
    return switch (decode_envelope(raw, .verified, key)) {
        .ok => |ok| std.mem.eql(u8, ok.payload, "ok"),
        .miss => false,
    };
}

// ==================================================================== State-Space AST Closure

const ParsedBundle = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    mod_ids: std.ArrayList(ast.ModuleId) = .empty,
    has_cfg: bool = false,
    usable: bool = false,

    fn parse(gpa: Allocator, mods: []const ModuleSlice, cfg_opt: ?[]const u8) Error!ParsedBundle {
        assert(mods.len <= std.math.maxInt(u32));
        var b: ParsedBundle = undefined;
        try b.strings.init_in_place(gpa);
        errdefer b.strings.deinit(gpa);
        ast.AstStore.init_in_place(&b.store);
        errdefer b.store.deinit(gpa);
        ast.CfgSpec.init_in_place(&b.cfg);
        errdefer b.cfg.deinit(gpa);
        b.mod_ids = .empty;
        errdefer b.mod_ids.deinit(gpa);
        b.has_cfg = false;
        b.usable = false;
        if (mods.len == 0) return b;
        var imports: parser.Imports = .{ .allocator = gpa };
        defer imports.deinit();
        for (mods) |m| {
            var diag: parser.Diagnostic = .{};
            const first_mod: u32 = @intCast(b.store.modules.items.len);
            _ = parser.parse_module_imports(
                gpa,
                &b.strings,
                &b.store,
                m.bytes,
                &diag,
                &imports,
            ) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return b;
            };
            var idx = first_mod;
            while (idx < b.store.modules.items.len) : (idx += 1) {
                try b.mod_ids.append(gpa, idx);
            }
        }
        if (cfg_opt) |cfg_src| {
            cfg_parser.parse(gpa, &b.strings, cfg_src, &b.cfg) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return b;
            };
            b.has_cfg = true;
        }
        const has_roots = b.has_cfg and
            (b.cfg.spec_name != invalid or
                (b.cfg.init_name != invalid and b.cfg.next_name != invalid));
        b.usable = has_roots;
        assert(b.mod_ids.items.len >= mods.len);
        return b;
    }

    fn deinit(self: *ParsedBundle, gpa: Allocator) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        assert(!self.usable or self.has_cfg);
        self.mod_ids.deinit(gpa);
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
    }

    fn text_of(self: *const ParsedBundle, sid: StrId) []const u8 {
        assert(sid != invalid);
        const t = self.strings.get(sid);
        assert(t.len <= std.math.maxInt(u32));
        return t;
    }

    fn hash_opt_sid(self: *const ParsedBundle, h: *Blake3, sid: StrId) void {
        assert(self.usable);
        if (sid == invalid) {
            hash_u8(h, 0);
        } else {
            hash_u8(h, 1);
            hash_bytes(h, self.text_of(sid));
        }
        assert(self.has_cfg);
    }

    fn hash_sorted_sids(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        sids: []const StrId,
    ) Error!void {
        assert(sids.len <= std.math.maxInt(u32));
        var names = try gpa.alloc([]const u8, sids.len);
        defer gpa.free(names);
        for (sids, 0..) |sid, i| names[i] = self.text_of(sid);
        std.mem.sort([]const u8, names, {}, less_bytes);
        hash_u32(h, @intCast(names.len));
        for (names) |nm| hash_bytes(h, nm);
        assert(names.len == sids.len);
    }

    fn hash_state_space_cfg(self: *const ParsedBundle, gpa: Allocator, h: *Blake3) Error!void {
        assert(self.usable);
        assert(self.has_cfg);
        self.hash_opt_sid(h, self.cfg.spec_name);
        self.hash_opt_sid(h, self.cfg.init_name);
        self.hash_opt_sid(h, self.cfg.next_name);
        self.hash_opt_sid(h, self.cfg.symmetry);
        self.hash_opt_sid(h, self.cfg.view);
        try self.hash_sorted_sids(gpa, h, self.cfg.constraints.items);
        try self.hash_sorted_sids(gpa, h, self.cfg.action_constraints.items);
        try self.hash_cfg_constants(gpa, h);
    }

    fn hash_cfg_constants(self: *const ParsedBundle, gpa: Allocator, h: *Blake3) Error!void {
        assert(self.has_cfg);
        const cs = self.cfg.constants.items;
        const order = try gpa.alloc(usize, cs.len);
        defer gpa.free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        const Ctx = struct {
            b: *const ParsedBundle,
            fn less(ctx: @This(), ia: usize, ib: usize) bool {
                const a = ctx.b.cfg.constants.items[ia];
                const bb = ctx.b.cfg.constants.items[ib];
                const o1 = std.mem.order(u8, ctx.b.text_of(a.name), ctx.b.text_of(bb.name));
                if (o1 != .eq) return o1 == .lt;
                return ia < ib;
            }
        };
        std.mem.sort(usize, order, Ctx{ .b = self }, Ctx.less);
        hash_u32(h, @intCast(cs.len));
        var stack: std.ArrayList(ast.RangeSlice) = .empty;
        defer stack.deinit(gpa);
        for (order) |idx| {
            const c = cs[idx];
            hash_bytes(h, self.text_of(c.name));
            self.hash_opt_sid(h, c.module_name);
            hash_u8(h, @intFromEnum(c.kind));
            hash_i64(h, c.int_val);
            hash_u8(h, @intFromBool(c.bool_val));
            self.hash_opt_sid(h, c.str_val);
            self.hash_opt_sid(h, c.override_name);
            try self.hash_const_items(gpa, h, c.items, &stack);
        }
        assert(order.len == cs.len);
    }

    fn hash_const_items(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        root: ast.RangeSlice,
        stack: *std.ArrayList(ast.RangeSlice),
    ) Error!void {
        assert(stack.items.len == 0);
        if (root.len == 0) {
            hash_u32(h, 0);
            return;
        }
        try stack.append(gpa, root);
        var guard: usize = 0;
        while (stack.pop()) |range| : (guard += 1) {
            assert(guard < ast_walk_cap);
            const slice = ast.AstStore.get_slice(ast.CfgConstVal, &self.cfg.const_items, range);
            hash_u32(h, @intCast(slice.len));
            for (slice) |item| {
                hash_u8(h, @intFromEnum(item));
                switch (item) {
                    .int_val => |iv| hash_i64(h, iv),
                    .bool_val => |bv| hash_u8(h, @intFromBool(bv)),
                    .str_val => |sv| hash_bytes(h, self.text_of(sv)),
                    .model_val => |mv| hash_bytes(h, self.text_of(mv)),
                    .set_vals => |sub| try stack.append(gpa, sub),
                }
            }
        }
        assert(stack.items.len == 0);
    }

    fn hash_state_space_modules(self: *const ParsedBundle, gpa: Allocator, h: *Blake3) Error!void {
        assert(self.usable);
        var reachable: std.AutoHashMapUnmanaged(StrId, void) = .empty;
        defer reachable.deinit(gpa);
        var queue: std.ArrayList(StrId) = .empty;
        defer queue.deinit(gpa);
        try self.seed_state_space_roots(gpa, &reachable, &queue);
        try self.close_reachable_defs(gpa, &reachable, &queue);

        hash_u32(h, @intCast(self.mod_ids.items.len));
        var expr_stack: std.ArrayList(NodeId) = .empty;
        defer expr_stack.deinit(gpa);
        for (self.mod_ids.items) |mid| {
            try self.hash_module_closure(gpa, h, mid, &reachable, &expr_stack);
        }
        assert(expr_stack.items.len == 0);
    }

    fn seed_state_space_roots(
        self: *const ParsedBundle,
        gpa: Allocator,
        reachable: *std.AutoHashMapUnmanaged(StrId, void),
        queue: *std.ArrayList(StrId),
    ) Error!void {
        assert(self.has_cfg);
        const singles = [_]StrId{
            self.cfg.spec_name,
            self.cfg.init_name,
            self.cfg.next_name,
            self.cfg.symmetry,
            self.cfg.view,
        };
        for (singles) |sid| try mark_name(gpa, reachable, queue, sid);
        for (self.cfg.constraints.items) |sid| try mark_name(gpa, reachable, queue, sid);
        for (self.cfg.action_constraints.items) |sid| try mark_name(gpa, reachable, queue, sid);
        for (self.cfg.constants.items) |c| {
            try mark_name(gpa, reachable, queue, c.override_name);
        }
        var expr_stack: std.ArrayList(NodeId) = .empty;
        defer expr_stack.deinit(gpa);
        for (self.store.modules.items) |mod| {
            for (ast.AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, mod.assumes)) |a| {
                try self.collect_expr_refs(gpa, a.body, reachable, queue, &expr_stack);
            }
            for (ast.AstStore.get_slice(ast.InstId, &self.store.inst_ids, mod.insts)) |iid| {
                const inst = self.store.insts.items[iid];
                for (ast.AstStore.get_slice(ast.Subst, &self.store.substs, inst.substs)) |sub| {
                    try self.collect_expr_refs(gpa, sub.expr, reachable, queue, &expr_stack);
                }
            }
            for (ast.AstStore.get_slice(ast.DefId, &self.store.def_ids, mod.defs)) |did| {
                const d = self.store.defs.items[did];
                if (d.inst_id != invalid) try mark_name(gpa, reachable, queue, d.name);
            }
        }
        assert(expr_stack.items.len == 0);
    }

    fn close_reachable_defs(
        self: *const ParsedBundle,
        gpa: Allocator,
        reachable: *std.AutoHashMapUnmanaged(StrId, void),
        queue: *std.ArrayList(StrId),
    ) Error!void {
        assert(reachable.count() >= queue.items.len);
        var expr_stack: std.ArrayList(NodeId) = .empty;
        defer expr_stack.deinit(gpa);
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            assert(head < ast_walk_cap);
            const target = queue.items[head];
            for (self.store.defs.items) |d| {
                if (d.name != target) continue;
                if (d.body != invalid) {
                    try self.collect_expr_refs(gpa, d.body, reachable, queue, &expr_stack);
                }
                if (d.inst_id != invalid) {
                    const inst = self.store.insts.items[d.inst_id];
                    for (ast.AstStore.get_slice(ast.Subst, &self.store.substs, inst.substs)) |sub| {
                        try self.collect_expr_refs(gpa, sub.expr, reachable, queue, &expr_stack);
                    }
                }
            }
        }
        assert(expr_stack.items.len == 0);
    }

    fn hash_module_closure(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        mid: ast.ModuleId,
        reachable: *const std.AutoHashMapUnmanaged(StrId, void),
        expr_stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(mid < self.store.modules.items.len);
        assert(expr_stack.items.len == 0);
        const mod = self.store.modules.items[mid];
        hash_bytes(h, self.text_of(mod.name));
        try self.hash_str_range(h, mod.extends);
        try self.hash_str_range(h, mod.variables);
        self.hash_params(h, mod.constants);
        const assumes = ast.AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, mod.assumes);
        hash_u32(h, @intCast(assumes.len));
        for (assumes) |a| {
            hash_u8(h, @intFromBool(a.is_axiom));
            try self.hash_expr(gpa, h, a.body, expr_stack);
        }
        const insts = ast.AstStore.get_slice(ast.InstId, &self.store.inst_ids, mod.insts);
        hash_u32(h, @intCast(insts.len));
        for (insts) |iid| try self.hash_inst(gpa, h, iid, expr_stack);
        const defs = ast.AstStore.get_slice(ast.DefId, &self.store.def_ids, mod.defs);
        var kept: u32 = 0;
        for (defs) |did| {
            const d = self.store.defs.items[did];
            if (!reachable.contains(d.name)) continue;
            kept += 1;
            try self.hash_def(gpa, h, d, expr_stack);
        }
        hash_u32(h, kept);
    }

    fn hash_str_range(self: *const ParsedBundle, h: *Blake3, r: ast.RangeSlice) Error!void {
        assert(@as(u64, r.start) + r.len <= self.store.str_ids.items.len);
        const sids = ast.AstStore.get_slice(StrId, &self.store.str_ids, r);
        hash_u32(h, @intCast(sids.len));
        for (sids) |sid| hash_bytes(h, self.text_of(sid));
        assert(sids.len == r.len);
    }

    fn hash_inst(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        iid: ast.InstId,
        expr_stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(iid < self.store.insts.items.len);
        const inst = self.store.insts.items[iid];
        self.hash_opt_sid(h, inst.alias);
        hash_bytes(h, self.text_of(inst.module_name));
        hash_u8(h, @intFromBool(inst.is_local));
        const ps = ast.AstStore.get_slice(ast.Param, &self.store.params, inst.params);
        hash_u32(h, @intCast(ps.len));
        for (ps) |p| {
            hash_bytes(h, self.text_of(p.name));
            hash_u8(h, p.arity);
        }
        const subs = ast.AstStore.get_slice(ast.Subst, &self.store.substs, inst.substs);
        hash_u32(h, @intCast(subs.len));
        for (subs) |sub| {
            hash_bytes(h, self.text_of(sub.target));
            try self.hash_expr(gpa, h, sub.expr, expr_stack);
        }
        assert(expr_stack.items.len == 0);
    }

    fn hash_def(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        d: ast.DefNode,
        expr_stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(d.name != invalid);
        hash_bytes(h, self.text_of(d.name));
        hash_u8(h, @intFromBool(d.is_local));
        hash_u8(h, @intFromBool(d.is_recursive));
        const ps = ast.AstStore.get_slice(ast.Param, &self.store.params, d.params);
        hash_u32(h, @intCast(ps.len));
        for (ps) |p| {
            hash_bytes(h, self.text_of(p.name));
            hash_u8(h, p.arity);
        }
        if (d.body != invalid) {
            hash_u8(h, 1);
            try self.hash_expr(gpa, h, d.body, expr_stack);
        } else {
            hash_u8(h, 0);
        }
        if (d.inst_id != invalid) {
            hash_u8(h, 1);
            try self.hash_inst(gpa, h, d.inst_id, expr_stack);
        } else {
            hash_u8(h, 0);
        }
        assert(expr_stack.items.len == 0);
    }

    /// Hashes the invariant's name and every module's header and by-name definition closure
    /// reachable from it (name-based reachability over-approximates, so edits never hide).
    fn hash_invariant_closure(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        name: StrId,
    ) Error!void {
        assert(self.usable);
        assert(name != invalid);
        var reachable: std.AutoHashMapUnmanaged(StrId, void) = .empty;
        defer reachable.deinit(gpa);
        var queue: std.ArrayList(StrId) = .empty;
        defer queue.deinit(gpa);
        try mark_name(gpa, &reachable, &queue, name);
        try self.close_reachable_defs(gpa, &reachable, &queue);
        hash_bytes(h, self.text_of(name));
        hash_u32(h, @intCast(self.mod_ids.items.len));
        var expr_stack: std.ArrayList(NodeId) = .empty;
        defer expr_stack.deinit(gpa);
        for (self.mod_ids.items) |mid| {
            try self.hash_module_closure(gpa, h, mid, &reachable, &expr_stack);
        }
    }

    fn hash_invariant_clauses(self: *const ParsedBundle, gpa: Allocator, h: *Blake3) Error!void {
        assert(self.usable);
        var expr_stack: std.ArrayList(NodeId) = .empty;
        defer expr_stack.deinit(gpa);
        try self.hash_named_pred_list(gpa, h, self.cfg.invariants.items, &expr_stack);
        try self.hash_named_pred_list(gpa, h, self.cfg.properties.items, &expr_stack);
        assert(expr_stack.items.len == 0);
    }

    fn hash_named_pred_list(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        sids: []const StrId,
        expr_stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(sids.len <= std.math.maxInt(u32));
        const order = try gpa.alloc(StrId, sids.len);
        defer gpa.free(order);
        @memcpy(order, sids);
        const Ctx = struct {
            b: *const ParsedBundle,
            fn less(ctx: @This(), a: StrId, bb: StrId) bool {
                return std.mem.order(u8, ctx.b.text_of(a), ctx.b.text_of(bb)) == .lt;
            }
        };
        std.mem.sort(StrId, order, Ctx{ .b = self }, Ctx.less);
        hash_u32(h, @intCast(order.len));
        for (order) |sid| {
            hash_bytes(h, self.text_of(sid));
            for (self.store.defs.items) |d| {
                if (d.name == sid) try self.hash_def(gpa, h, d, expr_stack);
            }
        }
        assert(expr_stack.items.len == 0);
    }

    fn collect_expr_refs(
        self: *const ParsedBundle,
        gpa: Allocator,
        root: NodeId,
        reachable: *std.AutoHashMapUnmanaged(StrId, void),
        queue: *std.ArrayList(StrId),
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(stack.items.len == 0);
        if (root == invalid) return;
        try stack.append(gpa, root);
        var guard: usize = 0;
        while (stack.pop()) |nid| : (guard += 1) {
            assert(guard < ast_walk_cap);
            if (nid == invalid) continue;
            const e = self.store.nodes.items[nid];
            switch (e) {
                .ident => |id| {
                    try mark_name(gpa, reachable, queue, id.name);
                    try mark_name(gpa, reachable, queue, id.module_alias);
                },
                .apply => |ap| {
                    try mark_name(gpa, reachable, queue, ap.op_name);
                    try mark_name(gpa, reachable, queue, ap.module_alias);
                },
                else => {},
            }
            try self.push_expr_children(gpa, e, stack);
        }
        assert(stack.items.len == 0);
    }

    fn hash_expr(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        root: NodeId,
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(stack.items.len == 0);
        if (root == invalid) {
            hash_u8(h, 0xff);
            return;
        }
        try stack.append(gpa, root);
        var guard: usize = 0;
        while (stack.pop()) |nid| : (guard += 1) {
            assert(guard < ast_walk_cap);
            if (nid == invalid) {
                hash_u8(h, 0xff);
                continue;
            }
            const e = self.store.nodes.items[nid];
            hash_u8(h, @intFromEnum(e));
            self.hash_expr_meta(h, e);
            try self.push_expr_children(gpa, e, stack);
        }
        assert(stack.items.len == 0);
    }

    fn hash_str_ids(self: *const ParsedBundle, h: *Blake3, r: ast.RangeSlice) void {
        assert(self.usable);
        assert(@as(u64, r.start) + r.len <= self.store.str_ids.items.len);
        hash_u32(h, r.len);
        for (ast.AstStore.get_slice(StrId, &self.store.str_ids, r)) |sid| {
            hash_bytes(h, self.text_of(sid));
        }
    }

    fn hash_params(self: *const ParsedBundle, h: *Blake3, r: ast.RangeSlice) void {
        assert(self.usable);
        assert(@as(u64, r.start) + r.len <= self.store.params.items.len);
        hash_u32(h, r.len);
        for (ast.AstStore.get_slice(ast.Param, &self.store.params, r)) |p| {
            hash_bytes(h, self.text_of(p.name));
            hash_u8(h, p.arity);
        }
    }

    fn hash_bound(self: *const ParsedBundle, h: *Blake3, b: ast.Bound) void {
        assert(self.usable);
        assert(@as(u64, b.names.start) + b.names.len <= self.store.str_ids.items.len);
        hash_u8(h, @intFromBool(b.is_tuple));
        self.hash_str_ids(h, b.names);
    }

    fn hash_bounds(self: *const ParsedBundle, h: *Blake3, r: ast.RangeSlice) void {
        assert(self.usable);
        assert(@as(u64, r.start) + r.len <= self.store.bounds.items.len);
        hash_u32(h, r.len);
        for (ast.AstStore.get_slice(ast.Bound, &self.store.bounds, r)) |b| {
            self.hash_bound(h, b);
        }
    }

    fn hash_except_meta(self: *const ParsedBundle, h: *Blake3, updates_r: ast.RangeSlice) void {
        assert(self.usable);
        assert(@as(u64, updates_r.start) + updates_r.len <= self.store.except_updates.items.len);
        const ups = ast.AstStore.get_slice(ast.ExceptUpdate, &self.store.except_updates, updates_r);
        hash_u32(h, @intCast(ups.len));
        for (ups) |up| {
            const ps = ast.AstStore.get_slice(
                ast.ExceptPathElem,
                &self.store.except_paths,
                up.path,
            );
            hash_u32(h, @intCast(ps.len));
            for (ps) |pe| {
                hash_u8(h, @intFromBool(pe.is_field));
                if (pe.is_field) hash_bytes(h, self.text_of(pe.field_name));
            }
        }
    }

    fn hash_let_meta(
        self: *const ParsedBundle,
        h: *Blake3,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
    ) void {
        assert(self.usable);
        assert(@as(u64, defs_r.start) + defs_r.len <= self.store.def_ids.items.len);
        const ds = ast.AstStore.get_slice(ast.DefId, &self.store.def_ids, defs_r);
        hash_u32(h, @intCast(ds.len));
        for (ds) |did| {
            const d = self.store.defs.items[did];
            hash_bytes(h, self.text_of(d.name));
            self.hash_params(h, d.params);
            hash_u8(h, @intFromBool(d.is_local));
            hash_u8(h, @intFromBool(d.is_recursive));
        }
        const is = ast.AstStore.get_slice(ast.InstId, &self.store.inst_ids, insts_r);
        hash_u32(h, @intCast(is.len));
        for (is) |iid| {
            const inst = self.store.insts.items[iid];
            self.hash_opt_sid(h, inst.alias);
            hash_bytes(h, self.text_of(inst.module_name));
            self.hash_params(h, inst.params);
            hash_u8(h, @intFromBool(inst.is_local));
            const subs = ast.AstStore.get_slice(ast.Subst, &self.store.substs, inst.substs);
            hash_u32(h, @intCast(subs.len));
            for (subs) |sub| hash_bytes(h, self.text_of(sub.target));
        }
    }

    fn hash_subexpr_part(self: *const ParsedBundle, h: *Blake3, part: ast.SubexprPart) void {
        assert(self.usable);
        assert(self.has_cfg);
        hash_u8(h, @intFromEnum(part));
        switch (part) {
            .index => |idx| hash_u32(h, idx),
            .name => |sid| hash_bytes(h, self.text_of(sid)),
            .bind_args => |args| hash_u32(h, args.len),
            .left, .right, .body, .at => {},
        }
    }

    fn hash_expr_meta(self: *const ParsedBundle, h: *Blake3, e: ast.Expr) void {
        assert(self.usable);
        switch (e) {
            .bool_lit => |v| hash_u8(h, @intFromBool(v)),
            .int_lit => |v| hash_i64(h, v),
            .str_lit => |s| hash_bytes(h, self.text_of(s)),
            .ident => |id| {
                hash_bytes(h, self.text_of(id.name));
                self.hash_opt_sid(h, id.module_alias);
            },
            .op => |o| {
                hash_u8(h, @intFromEnum(o.kind));
                hash_u32(h, o.args.len);
            },
            .apply => |ap| {
                hash_bytes(h, self.text_of(ap.op_name));
                self.hash_opt_sid(h, ap.module_alias);
                hash_u32(h, ap.args.len);
            },
            .apply_expr => |ae| hash_u32(h, ae.args.len),
            .fcn_apply => |fa| hash_u32(h, fa.args.len),
            .field_access => |fa| hash_bytes(h, self.text_of(fa.field)),
            .case_expr => |ce| {
                hash_u32(h, ce.arms.len);
                hash_u8(h, @intFromBool(ce.other != ast.invalid_id));
            },
            .let_in => |li| self.hash_let_meta(h, li.defs, li.insts),
            .quant => |q| {
                hash_u8(h, @intFromBool(q.is_forall));
                self.hash_bounds(h, q.bounds);
            },
            .choose => |ch| self.hash_bound(h, ch.bound),
            .set_filter => |sf| self.hash_bound(h, sf.bound),
            .set_map => |sm| self.hash_bounds(h, sm.bounds),
            .fcn_def => |fd| {
                self.hash_opt_sid(h, fd.rec_name);
                self.hash_bounds(h, fd.bounds);
            },
            .record, .record_set => |r| {
                const fs = ast.AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
                hash_u32(h, @intCast(fs.len));
                for (fs) |f| hash_bytes(h, self.text_of(f.name));
            },
            .except => |ex| self.hash_except_meta(h, ex.updates),
            .lambda => |lm| self.hash_params(h, lm.params),
            .temporal_quant => |tq| {
                hash_u8(h, @intFromBool(tq.is_forall));
                self.hash_str_ids(h, tq.names);
            },
            .label => |lb| {
                hash_bytes(h, self.text_of(lb.name));
                self.hash_str_ids(h, lb.params);
            },
            .subexpr => |se| self.hash_subexpr_part(h, se.part),
            .at_val, .if_expr => {},
        }
        assert(self.has_cfg);
    }

    fn push_expr_children(
        self: *const ParsedBundle,
        gpa: Allocator,
        e: ast.Expr,
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(stack.items.len < ast_walk_cap);
        switch (e) {
            .bool_lit, .int_lit, .str_lit, .ident, .at_val => {},
            .op => |o| try self.push_node_range(gpa, o.args, stack),
            .apply => |ap| try self.push_node_range(gpa, ap.args, stack),
            .apply_expr => |ae| {
                try self.push_node_range(gpa, ae.args, stack);
                try stack.append(gpa, ae.callee);
            },
            .fcn_apply => |fa| {
                try self.push_node_range(gpa, fa.args, stack);
                try stack.append(gpa, fa.fcn);
            },
            .field_access => |fa| try stack.append(gpa, fa.rec),
            .if_expr => |ie| {
                try stack.append(gpa, ie.else_br);
                try stack.append(gpa, ie.then_br);
                try stack.append(gpa, ie.cond);
            },
            .case_expr => |ce| try self.push_case_children(gpa, ce.arms, ce.other, stack),
            .let_in => |li| try self.push_let_children(gpa, li.defs, li.insts, li.body, stack),
            .quant => |q| {
                try stack.append(gpa, q.body);
                try self.push_bounds(gpa, q.bounds, stack);
            },
            .choose => |ch| {
                try stack.append(gpa, ch.body);
                try stack.append(gpa, ch.bound.set_node);
            },
            .set_filter => |sf| {
                try stack.append(gpa, sf.pred);
                try stack.append(gpa, sf.bound.set_node);
            },
            .set_map => |sm| {
                try stack.append(gpa, sm.elem);
                try self.push_bounds(gpa, sm.bounds, stack);
            },
            .fcn_def => |fd| {
                try stack.append(gpa, fd.body);
                try self.push_bounds(gpa, fd.bounds, stack);
            },
            .record, .record_set => |r| try self.push_field_nodes(gpa, r, stack),
            .except => |ex| try self.push_except_children(gpa, ex.base, ex.updates, stack),
            .lambda => |lm| try stack.append(gpa, lm.body),
            .temporal_quant => |tq| try stack.append(gpa, tq.body),
            .label => |lb| try stack.append(gpa, lb.body),
            .subexpr => |se| {
                if (se.part == .bind_args) try self.push_node_range(gpa, se.part.bind_args, stack);
                try stack.append(gpa, se.base);
            },
        }
        assert(stack.items.len <= ast_walk_cap);
    }

    fn push_case_children(
        self: *const ParsedBundle,
        gpa: Allocator,
        arms_r: ast.RangeSlice,
        other: NodeId,
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(@as(u64, arms_r.start) + arms_r.len <= self.store.case_arms.items.len);
        try stack.append(gpa, other);
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.store.case_arms, arms_r);
        var k = arms.len;
        while (k > 0) {
            k -= 1;
            try stack.append(gpa, arms[k].body);
            try stack.append(gpa, arms[k].guard);
        }
        assert(stack.items.len <= ast_walk_cap);
    }

    fn push_field_nodes(
        self: *const ParsedBundle,
        gpa: Allocator,
        r: ast.RangeSlice,
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(@as(u64, r.start) + r.len <= self.store.field_nodes.items.len);
        const fs = ast.AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
        var k = fs.len;
        while (k > 0) {
            k -= 1;
            try stack.append(gpa, fs[k].node);
        }
        assert(stack.items.len <= ast_walk_cap);
    }

    fn push_let_children(
        self: *const ParsedBundle,
        gpa: Allocator,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
        body: NodeId,
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(stack.items.len < ast_walk_cap);
        try stack.append(gpa, body);
        const ds = ast.AstStore.get_slice(ast.DefId, &self.store.def_ids, defs_r);
        for (ds) |did| try stack.append(gpa, self.store.defs.items[did].body);
        const is = ast.AstStore.get_slice(ast.InstId, &self.store.inst_ids, insts_r);
        for (is) |iid| {
            const subs = ast.AstStore.get_slice(
                ast.Subst,
                &self.store.substs,
                self.store.insts.items[iid].substs,
            );
            for (subs) |sub| try stack.append(gpa, sub.expr);
        }
        assert(stack.items.len <= ast_walk_cap);
    }

    fn push_except_children(
        self: *const ParsedBundle,
        gpa: Allocator,
        base: NodeId,
        updates_r: ast.RangeSlice,
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(stack.items.len < ast_walk_cap);
        const ups = ast.AstStore.get_slice(ast.ExceptUpdate, &self.store.except_updates, updates_r);
        var k = ups.len;
        while (k > 0) {
            k -= 1;
            try stack.append(gpa, ups[k].value);
            const ps = ast.AstStore.get_slice(
                ast.ExceptPathElem,
                &self.store.except_paths,
                ups[k].path,
            );
            var j = ps.len;
            while (j > 0) {
                j -= 1;
                if (!ps[j].is_field) try stack.append(gpa, ps[j].key_node);
            }
        }
        try stack.append(gpa, base);
        assert(stack.items.len <= ast_walk_cap);
    }

    fn push_node_range(
        self: *const ParsedBundle,
        gpa: Allocator,
        r: ast.RangeSlice,
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(@as(u64, r.start) + r.len <= self.store.node_ids.items.len);
        const xs = ast.AstStore.get_slice(NodeId, &self.store.node_ids, r);
        var k = xs.len;
        while (k > 0) {
            k -= 1;
            try stack.append(gpa, xs[k]);
        }
        assert(stack.items.len <= ast_walk_cap);
    }

    fn push_bounds(
        self: *const ParsedBundle,
        gpa: Allocator,
        r: ast.RangeSlice,
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(@as(u64, r.start) + r.len <= self.store.bounds.items.len);
        const bs = ast.AstStore.get_slice(ast.Bound, &self.store.bounds, r);
        var k = bs.len;
        while (k > 0) {
            k -= 1;
            try stack.append(gpa, bs[k].set_node);
        }
        assert(stack.items.len <= ast_walk_cap);
    }
};

fn mark_name(
    gpa: Allocator,
    reachable: *std.AutoHashMapUnmanaged(StrId, void),
    queue: *std.ArrayList(StrId),
    sid: StrId,
) Error!void {
    assert(reachable.count() <= ast_walk_cap);
    if (sid == invalid) return;
    if (reachable.contains(sid)) return;
    try reachable.put(gpa, sid, {});
    try queue.append(gpa, sid);
    assert(reachable.contains(sid));
}

// ==================================================================== Envelope & Payload Codecs

/// Wraps `payload` with the verified 64-byte header and 32-byte BLAKE3 footer.
pub fn encode_envelope(
    gpa: Allocator,
    kind: EntryKind,
    key: Digest,
    generation: u64,
    payload: []const u8,
) Error![]u8 {
    assert(payload.len <= max_cache_file_bytes - envelope_overhead);
    const total = envelope_overhead + payload.len;
    const out = try gpa.alloc(u8, total);
    @memcpy(out[0..8], &cache_magic);
    std.mem.writeInt(u32, out[8..12], cache_format_version, .little);
    std.mem.writeInt(u32, out[12..16], @intFromEnum(kind), .little);
    std.mem.writeInt(u64, out[16..24], generation, .little);
    std.mem.writeInt(u64, out[24..32], payload.len, .little);
    @memcpy(out[32..64], &key);
    @memcpy(out[64 .. 64 + payload.len], payload);
    var digest: Digest = undefined;
    Blake3.hash(out[0 .. 64 + payload.len], &digest, .{});
    @memcpy(out[64 + payload.len .. total], &digest);
    assert(out.len == total);
    return out;
}

/// Verifies magic, version, entry kind, key binding, length, and BLAKE3 footer.
/// Never fails with an error or trusts corrupt bytes; returns clean `.miss`.
pub fn decode_envelope(
    raw: []const u8,
    expected_kind: EntryKind,
    expected_key: Digest,
) EnvelopeResult {
    assert(expected_key.len == 32);
    assert(envelope_overhead == 96);
    if (raw.len < envelope_overhead) return .{ .miss = .corrupt_truncated };
    if (!std.mem.eql(u8, raw[0..8], &cache_magic)) return .{ .miss = .corrupt_magic };
    const ver = std.mem.readInt(u32, raw[8..12], .little);
    if (ver != cache_format_version) return .{ .miss = .corrupt_version };
    const kind_raw = std.mem.readInt(u32, raw[12..16], .little);
    if (kind_raw != @intFromEnum(expected_kind)) return .{ .miss = .corrupt_kind };
    const gen = std.mem.readInt(u64, raw[16..24], .little);
    const plen = std.mem.readInt(u64, raw[24..32], .little);
    if (plen > raw.len - envelope_overhead or raw.len != envelope_overhead + plen) {
        return .{ .miss = .corrupt_truncated };
    }
    const body_end = envelope_header_len + @as(usize, @intCast(plen));
    var expected_mac: Digest = undefined;
    Blake3.hash(raw[0..body_end], &expected_mac, .{});
    if (!std.mem.eql(u8, &expected_mac, raw[body_end .. body_end + envelope_footer_len])) {
        return .{ .miss = .corrupt_checksum };
    }
    if (!std.mem.eql(u8, raw[32..64], &expected_key)) {
        return .{ .miss = .corrupt_key_mismatch };
    }
    return .{ .ok = .{ .generation = gen, .payload = raw[envelope_header_len..body_end] } };
}

fn put_opt_str(gpa: Allocator, out: *std.ArrayList(u8), s_opt: ?[]const u8) Error!void {
    assert(out.items.len <= max_cache_file_bytes);
    if (s_opt) |s| {
        assert(s.len <= max_text_field_len);
        try disk_store.put_u8(gpa, out, 1);
        try disk_store.put_bytes(gpa, out, s);
    } else {
        try disk_store.put_u8(gpa, out, 0);
    }
    assert(out.items.len >= 1);
}

fn decode_opt_str(gpa: Allocator, cur: *disk_store.Cursor, out: *?[]const u8) Error!bool {
    assert(cur.pos <= cur.data.len);
    assert(out.* == null);
    const tag = cur.read_u8() catch return false;
    if (tag == 0) return true;
    if (tag != 1) return false;
    const sl = cur.read_bytes() catch return false;
    if (sl.len > max_text_field_len) return false;
    out.* = try gpa.dupe(u8, sl);
    return true;
}

pub fn encode_stage1_payload(gpa: Allocator, e: *const Stage1Entry) Error![]u8 {
    assert(e.distinct <= e.generated or e.generated == 0);
    assert(e.init_distinct <= e.init_generated or e.init_generated == 0);
    assert(e.loop_to == null or e.loop_to.? >= -1);
    assert(e.outdegree.min <= e.outdegree.max);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try encode_stage1_meta(gpa, &out, e);
    try out.appendSlice(gpa, &e.invariants_hash);
    try put_opt_str(gpa, &out, e.violated_name);
    try put_opt_str(gpa, &out, e.message);
    try put_opt_str(gpa, &out, e.trace_summary);
    return out.toOwnedSlice(gpa);
}

fn encode_stage1_meta(gpa: Allocator, out: *std.ArrayList(u8), e: *const Stage1Entry) Error!void {
    assert(e.loop_to == null or e.loop_to.? >= -1);
    assert(e.outdegree.min <= e.outdegree.max);
    try disk_store.put_u8(gpa, out, @intFromEnum(e.status));
    const flags: u8 = @as(u8, @intFromBool(e.eval_nested)) |
        (@as(u8, @intFromBool(e.initial_violation)) << 1) |
        (@as(u8, @intFromBool(e.safety_temporal)) << 2) |
        (@as(u8, @intFromBool(e.used_bitpack)) << 3) |
        (@as(u8, @intFromBool(e.por_active)) << 4) |
        (@as(u8, @intFromBool(e.symbolic_active)) << 5) |
        (@as(u8, @intFromBool(e.symbolic_proved)) << 6) |
        (@as(u8, @intFromBool(e.auto_sym_active)) << 7);
    try disk_store.put_u8(gpa, out, flags);
    try disk_store.put_u32(gpa, out, e.eval_code);
    for ([_]u64{ e.generated, e.distinct, e.queue }) |v| try disk_store.put_u64(gpa, out, v);
    try disk_store.put_u32(gpa, out, e.depth);
    for ([_]u64{ e.init_generated, e.init_distinct }) |v| try disk_store.put_u64(gpa, out, v);
    if (e.loop_to) |lt| {
        try disk_store.put_u8(gpa, out, 1);
        try disk_store.put_i64(gpa, out, lt);
    } else {
        try disk_store.put_u8(gpa, out, 0);
    }
    const od = e.outdegree;
    for ([_]u32{ od.min, od.avg, od.p95, od.max }) |v| try disk_store.put_u32(gpa, out, v);
    try disk_store.put_u32(gpa, out, e.por_components);
    try disk_store.put_u32(gpa, out, e.por_invisible);
    try disk_store.put_u64(gpa, out, e.por_ample_commits);
    try disk_store.put_u32(gpa, out, e.symbolic_k);
    try disk_store.put_u32(gpa, out, e.auto_sym_blocks);
    try disk_store.put_u32(gpa, out, e.auto_sym_elems);
}

fn decode_outdegree(cur: *disk_store.Cursor) ?types.OutdegreeStats {
    assert(cur.pos <= cur.data.len);
    const od: types.OutdegreeStats = .{
        .min = cur.read_u32() catch return null,
        .avg = cur.read_u32() catch return null,
        .p95 = cur.read_u32() catch return null,
        .max = cur.read_u32() catch return null,
    };
    if (od.min > od.max or od.avg > od.max or od.p95 > od.max) return null;
    assert(od.min <= od.max);
    return od;
}

fn decode_stage1_meta(cur: *disk_store.Cursor) Error!?Stage1Entry {
    assert(cur.pos == 0);
    assert(cur.data.len <= max_cache_file_bytes);
    const st_raw = cur.read_u8() catch return null;
    const status = std.enums.fromInt(types.CheckStatus, st_raw) orelse return null;
    const flags = cur.read_u8() catch return null;
    const eval_code_u32 = cur.read_u32() catch return null;
    if (eval_code_u32 > std.math.maxInt(u16)) return null;
    if (eval_code_u32 != 0 and status != .runtime_error) return null;
    const eval_nested = (flags & 1) != 0;
    if (eval_nested and eval_code_u32 == 0) return null;
    const generated = cur.read_u64() catch return null;
    const distinct = cur.read_u64() catch return null;
    const queue = cur.read_u64() catch return null;
    if (generated > 0 and distinct > generated) return null;
    const depth = cur.read_u32() catch return null;
    const init_generated = cur.read_u64() catch return null;
    const init_distinct = cur.read_u64() catch return null;
    if (init_generated > 0 and init_distinct > init_generated) return null;
    const has_loop = cur.read_u8() catch return null;
    if (has_loop > 1) return null;
    const loop_to: ?i64 = if (has_loop == 1) blk: {
        const lt = cur.read_i64() catch return null;
        if (lt < -1) return null;
        break :blk lt;
    } else null;
    const outdegree = decode_outdegree(cur) orelse return null;
    const por_comp = cur.read_u32() catch return null;
    const por_inv = cur.read_u32() catch return null;
    const por_commits = cur.read_u64() catch return null;
    const sym_k = cur.read_u32() catch return null;
    const sym_blocks = cur.read_u32() catch return null;
    const sym_elems = cur.read_u32() catch return null;
    if (@max(por_comp, por_inv) > std.math.maxInt(u16)) return null;
    if (@max(sym_blocks, sym_elems) > std.math.maxInt(u16)) return null;
    return .{
        .status = status,
        .generated = generated,
        .distinct = distinct,
        .queue = queue,
        .depth = depth,
        .init_generated = init_generated,
        .init_distinct = init_distinct,
        .loop_to = loop_to,
        .outdegree = outdegree,
        .used_bitpack = (flags & 8) != 0,
        .eval_code = @intCast(eval_code_u32),
        .eval_nested = eval_nested,
        .initial_violation = (flags & 2) != 0,
        .safety_temporal = (flags & 4) != 0,
        .por_active = (flags & 16) != 0,
        .por_components = @intCast(por_comp),
        .por_invisible = @intCast(por_inv),
        .por_ample_commits = por_commits,
        .symbolic_active = (flags & 32) != 0,
        .symbolic_proved = (flags & 64) != 0,
        .symbolic_k = sym_k,
        .auto_sym_active = (flags & 128) != 0,
        .auto_sym_blocks = @intCast(sym_blocks),
        .auto_sym_elems = @intCast(sym_elems),
    };
}

pub fn decode_stage1_payload(gpa: Allocator, payload: []const u8) Error!?Stage1Entry {
    assert(payload.len <= max_cache_file_bytes);
    var cur: disk_store.Cursor = .{ .data = payload };
    var entry = (try decode_stage1_meta(&cur)) orelse return null;
    assert(cur.pos <= cur.data.len);
    const inv_slice = cur.take(32) catch return null;
    @memcpy(&entry.invariants_hash, inv_slice);
    errdefer entry.deinit(gpa);
    if (!try decode_opt_str(gpa, &cur, &entry.violated_name) or
        !try decode_opt_str(gpa, &cur, &entry.message) or
        !try decode_opt_str(gpa, &cur, &entry.trace_summary) or
        cur.pos != cur.data.len)
    {
        entry.deinit(gpa);
        return null;
    }
    assert(entry.invariants_hash.len == 32);
    return entry;
}

pub fn encode_stage2_payload(gpa: Allocator, e: *const Stage2Entry) Error![]u8 {
    assert(e.var_names.len == e.var_count);
    assert(e.state_depths.len == 0 or e.state_depths.len == e.state_count);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try disk_store.put_u64(gpa, &out, e.meta.generated);
    try disk_store.put_u64(gpa, &out, e.meta.distinct);
    try disk_store.put_u32(gpa, &out, e.meta.depth);
    try disk_store.put_u64(gpa, &out, e.meta.init_generated);
    try disk_store.put_u64(gpa, &out, e.meta.init_distinct);
    const od = e.meta.outdegree;
    for ([_]u32{ od.min, od.avg, od.p95, od.max }) |x| try disk_store.put_u32(gpa, &out, x);
    try disk_store.put_u8(gpa, &out, e.packed_kind);
    try out.appendSlice(gpa, &e.layout_digest);
    try disk_store.put_u32(gpa, &out, e.var_count);
    try disk_store.put_u32(gpa, &out, e.state_count);
    for (e.var_names) |vn| try disk_store.put_bytes(gpa, &out, vn);
    try disk_store.put_u8(gpa, &out, @intFromBool(e.state_depths.len > 0));
    for (e.state_depths) |d| try disk_store.put_u32(gpa, &out, d);
    try disk_store.put_u64(gpa, &out, e.encoded_rows.len);
    try out.appendSlice(gpa, e.encoded_rows);
    return out.toOwnedSlice(gpa);
}

pub fn decode_stage2_payload(gpa: Allocator, payload: []const u8) Error!?Stage2Entry {
    assert(payload.len <= max_cache_file_bytes);
    var cur: disk_store.Cursor = .{ .data = payload };
    const meta: Stage2Meta = .{
        .generated = cur.read_u64() catch return null,
        .distinct = cur.read_u64() catch return null,
        .depth = cur.read_u32() catch return null,
        .init_generated = cur.read_u64() catch return null,
        .init_distinct = cur.read_u64() catch return null,
        .outdegree = .{
            .min = cur.read_u32() catch return null,
            .avg = cur.read_u32() catch return null,
            .p95 = cur.read_u32() catch return null,
            .max = cur.read_u32() catch return null,
        },
    };
    const packed_kind = cur.read_u8() catch return null;
    if (cur.data.len - cur.pos < 32) return null;
    var layout_digest: Digest = undefined;
    @memcpy(&layout_digest, cur.data[cur.pos..][0..32]);
    cur.pos += 32;
    const var_count = cur.read_u32() catch return null;
    const state_count = cur.read_u32() catch return null;
    if (var_count > max_var_count or state_count > max_state_count) return null;
    const names = try gpa.alloc([]const u8, var_count);
    var filled: usize = 0;
    errdefer {
        for (names[0..filled]) |s| gpa.free(s);
        gpa.free(names);
    }
    var i: usize = 0;
    while (i < var_count) : (i += 1) {
        const sl = cur.read_bytes() catch {
            for (names[0..filled]) |s| gpa.free(s);
            gpa.free(names);
            return null;
        };
        if (sl.len == 0 or sl.len > 4096) {
            for (names[0..filled]) |s| gpa.free(s);
            gpa.free(names);
            return null;
        }
        names[i] = try gpa.dupe(u8, sl);
        filled = i + 1;
    }
    var entry = (try decode_stage2_tail(gpa, &cur, meta, var_count, state_count, names)) orelse
        return null;
    entry.packed_kind = packed_kind;
    entry.layout_digest = layout_digest;
    return entry;
}

fn decode_stage2_tail(
    gpa: Allocator,
    cur: *disk_store.Cursor,
    meta: Stage2Meta,
    var_count: u32,
    state_count: u32,
    names: [][]const u8,
) Error!?Stage2Entry {
    assert(names.len == var_count);
    assert(cur.pos <= cur.data.len);
    const has_depths = cur.read_u8() catch {
        free_var_names(gpa, names);
        return null;
    };
    if (has_depths > 1) {
        free_var_names(gpa, names);
        return null;
    }
    const depths = if (has_depths == 1)
        try gpa.alloc(u32, state_count)
    else
        try gpa.alloc(u32, 0);
    errdefer if (depths.len > 0) gpa.free(depths);
    for (depths) |*d| {
        d.* = cur.read_u32() catch {
            if (depths.len > 0) gpa.free(depths);
            free_var_names(gpa, names);
            return null;
        };
    }
    const rlen = cur.read_u64() catch {
        if (depths.len > 0) gpa.free(depths);
        free_var_names(gpa, names);
        return null;
    };
    if (rlen > cur.data.len - cur.pos or cur.pos + @as(usize, @intCast(rlen)) != cur.data.len) {
        if (depths.len > 0) gpa.free(depths);
        free_var_names(gpa, names);
        return null;
    }
    const rows_bytes = try gpa.dupe(u8, cur.data[cur.pos..]);
    return .{
        .meta = meta,
        .var_count = var_count,
        .state_count = state_count,
        .var_names = names,
        .state_depths = depths,
        .encoded_rows = rows_bytes,
    };
}

fn free_var_names(gpa: Allocator, names: [][]const u8) void {
    assert(names.len <= max_var_count);
    for (names) |s| gpa.free(s);
    if (names.len > 0) gpa.free(names);
    assert(names.len <= max_var_count);
}

// ==================================================================== Stage 2 Invariant Re-Check

/// Restores all cached rows from `entry` into `pool` (promoted permanent values).
/// Returns `false` cleanly if `entry.encoded_rows` is corrupt or truncated.
pub fn decode_stage2_rows(
    gpa: Allocator,
    pool: *ValuePool,
    entry: *const Stage2Entry,
    out_rows: *std.ArrayList(ValueId),
) Error!bool {
    assert(pool.consistent());
    assert(entry.var_names.len == entry.var_count);
    if (entry.packed_kind != 0) return false;
    const start_len = out_rows.items.len;
    var cur: disk_store.Cursor = .{ .data = entry.encoded_rows };
    const row_buf = try gpa.alloc(ValueId, entry.var_count);
    defer gpa.free(row_buf);
    var s: u32 = 0;
    while (s < entry.state_count) : (s += 1) {
        disk_store.decode_row(gpa, pool, &cur, entry.var_count, row_buf) catch |err| {
            out_rows.shrinkRetainingCapacity(start_len);
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return false;
        };
        for (row_buf) |v| {
            const pv = pool.promote(v) catch |err| {
                out_rows.shrinkRetainingCapacity(start_len);
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return false;
            };
            try out_rows.append(gpa, pv);
        }
    }
    if (cur.pos != cur.data.len) {
        out_rows.shrinkRetainingCapacity(start_len);
        return false;
    }
    return true;
}

/// Evaluates all `env.invariants` directly over cached Stage 2 state rows
/// WITHOUT re-running BFS. Streams one row at a time into scratch memory.
/// Returns `null` if variable layout mismatches or cached row bytes are corrupt
/// (caller should treat as clean miss and fall back to BFS).
pub fn recheck_invariants_from_stage2(
    gpa: Allocator,
    env: *ModelEnv,
    entry: *const Stage2Entry,
) Error!?types.CheckResult {
    assert(env.frozen);
    assert(entry.var_names.len == entry.var_count);
    if (entry.packed_kind != 0 or !vars_match(env, entry)) return null;
    const row_buf = try gpa.alloc(ValueId, entry.var_count);
    defer gpa.free(row_buf);
    var cur: disk_store.Cursor = .{ .data = entry.encoded_rows };
    defer if (env.drivers.items.len == 0) env.reset_scratch();

    var s: u32 = 0;
    while (s < entry.state_count) : (s += 1) {
        disk_store.decode_row(gpa, &env.pool, &cur, entry.var_count, row_buf) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return null;
        };
        if (try check_row_invariants(gpa, env, entry, s, row_buf)) |viol| return viol;
        env.reset_scratch();
    }
    if (cur.pos != cur.data.len) return null;
    return .{
        .status = .ok,
        .generated = entry.meta.generated,
        .distinct = entry.meta.distinct,
        .depth = entry.meta.depth,
        .init_generated = entry.meta.init_generated,
        .init_distinct = entry.meta.init_distinct,
    };
}

pub fn vars_match(env: *const ModelEnv, entry: *const Stage2Entry) bool {
    assert(env.frozen);
    assert(entry.var_names.len == entry.var_count);
    if (env.var_count() != entry.var_count) return false;
    for (env.vars.items, 0..) |sid, idx| {
        if (!std.mem.eql(u8, env.name_text(sid), entry.var_names[idx])) return false;
    }
    return true;
}

fn check_row_invariants(
    gpa: Allocator,
    env: *ModelEnv,
    entry: *const Stage2Entry,
    state_idx: u32,
    row_buf: []const ValueId,
) Error!?types.CheckResult {
    assert(row_buf.len == env.var_count());
    assert(state_idx < entry.state_count);
    const depth = if (entry.state_depths.len == entry.state_count)
        entry.state_depths[state_idx]
    else
        entry.meta.depth;
    for (env.invariants.items) |inv| {
        const holds = env.eval_pred(inv, row_buf, null) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return .{
                .status = .runtime_error,
                .eval_code = types.eval_code_invariant,
                .violated_name = try gpa.dupe(u8, env.name_text(inv.name)),
                .message = try gpa.dupe(u8, env.error_text()),
                .generated = entry.meta.generated,
                .distinct = entry.meta.distinct,
                .depth = depth,
                .init_generated = entry.meta.init_generated,
                .init_distinct = entry.meta.init_distinct,
            };
        };
        if (!holds) {
            return try build_stage2_violation(gpa, env, entry, inv.name, depth, row_buf);
        }
    }
    return null;
}

fn build_stage2_violation(
    gpa: Allocator,
    env: *ModelEnv,
    entry: *const Stage2Entry,
    inv_sid: StrId,
    depth: u32,
    row_buf: []const ValueId,
) Error!types.CheckResult {
    assert(inv_sid != invalid);
    assert(row_buf.len == env.var_count());
    const name = env.name_text(inv_sid);
    var trace: std.ArrayList(u8) = .empty;
    errdefer trace.deinit(gpa);
    try trace.print(gpa, "State {d}: <Cached reachable state>\n", .{@max(depth, 1)});
    for (env.vars.items, 0..) |v, k| {
        try trace.print(gpa, "/\\ {s} = ", .{env.name_text(v)});
        env.pool.format_value(row_buf[k], &trace) catch return error.OutOfMemory;
        try trace.append(gpa, '\n');
    }
    return .{
        .status = .invariant,
        .violated_name = try gpa.dupe(u8, name),
        .message = try std.fmt.allocPrint(
            gpa,
            "Invariant {s} is violated (verified from Stage 2 state-space cache).",
            .{name},
        ),
        .trace_text = try trace.toOwnedSlice(gpa),
        .generated = entry.meta.generated,
        .distinct = entry.meta.distinct,
        .depth = depth,
        .init_generated = entry.meta.init_generated,
        .init_distinct = entry.meta.init_distinct,
        .initial_violation = depth <= 1,
    };
}

// ==================================================================== Atomic Disk I/O & Eviction

fn next_generation() u64 {
    const gen = write_generation.fetchAdd(1, .monotonic);
    assert(gen >= 1);
    assert(gen < std.math.maxInt(u64));
    return gen;
}

fn process_pid_tag(io: std.Io) u64 {
    if (comptime is_wasm) return 0;
    if (comptime builtin.os.tag == .linux) {
        const raw = std.os.linux.getpid();
        assert(raw >= 0);
        return @intCast(raw);
    }
    if (comptime builtin.os.tag.isDarwin()) {
        const raw = std.c.getpid();
        assert(raw >= 0);
        return @intCast(raw);
    }
    assert(!is_wasm);
    const ns = std.Io.Timestamp.now(io, .awake).nanoseconds;
    const tag: u64 = @truncate(@as(u128, @bitCast(@as(i128, ns))));
    assert(@sizeOf(@TypeOf(tag)) == 8);
    return tag;
}

fn join_path(gpa: Allocator, dir: []const u8, name: []const u8) Error![]u8 {
    assert(dir.len > 0);
    assert(name.len > 0);
    const sep: []const u8 = if (dir[dir.len - 1] == '/') "" else "/";
    return std.fmt.allocPrint(gpa, "{s}{s}{s}", .{ dir, sep, name });
}

fn write_atomic_framed(
    gpa: Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    kind: EntryKind,
    key: Digest,
    payload: []const u8,
) Error!WriteStatus {
    assert(dir_path.len > 0);
    assert(payload.len <= max_cache_file_bytes - envelope_overhead);
    if (comptime is_wasm) return .disabled_wasm;
    const io = io_opt orelse return .disabled_wasm;
    const cwd = std.Io.Dir.cwd();
    cwd.createDirPath(io, dir_path) catch return .io_error;

    var name_buf: [80]u8 = undefined;
    const fname = entry_filename(&name_buf, kind, key);
    const final_path = try join_path(gpa, dir_path, fname);
    defer gpa.free(final_path);
    const gen = next_generation();
    const pid = process_pid_tag(io);
    const tmp_path = try std.fmt.allocPrint(gpa, "{s}.tmp.{d}.{d}", .{ final_path, pid, gen });
    defer gpa.free(tmp_path);

    const framed = try encode_envelope(gpa, kind, key, gen, payload);
    defer gpa.free(framed);

    var file = cwd.createFile(io, tmp_path, .{ .truncate = true }) catch return .io_error;
    file.writePositionalAll(io, framed, 0) catch {
        file.close(io);
        cwd.deleteFile(io, tmp_path) catch {};
        return .io_error;
    };
    file.close(io);
    std.Io.Dir.rename(cwd, tmp_path, cwd, final_path, io) catch {
        cwd.deleteFile(io, tmp_path) catch {};
        return .io_error;
    };
    return .written;
}

fn read_raw_entry(
    gpa: Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    kind: EntryKind,
    key: Digest,
    miss_out: *MissReason,
) Error!?[]u8 {
    assert(dir_path.len > 0);
    assert(key.len == 32);
    if (comptime is_wasm) {
        miss_out.* = .disabled_wasm;
        return null;
    }
    const io = io_opt orelse {
        miss_out.* = .disabled_wasm;
        return null;
    };
    var name_buf: [80]u8 = undefined;
    const fname = entry_filename(&name_buf, kind, key);
    const full_path = try join_path(gpa, dir_path, fname);
    defer gpa.free(full_path);

    const raw = std.Io.Dir.cwd().readFileAlloc(
        io,
        full_path,
        gpa,
        .limited(max_cache_file_bytes),
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        miss_out.* = if (err == error.FileNotFound) .not_found else .io_error;
        return null;
    };
    return raw;
}

pub fn put_stage1(
    gpa: Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    key: Digest,
    entry: *const Stage1Entry,
) Error!WriteStatus {
    assert(dir_path.len > 0);
    assert(key.len == 32);
    if (comptime is_wasm) return .disabled_wasm;
    const payload = try encode_stage1_payload(gpa, entry);
    defer gpa.free(payload);
    return write_atomic_framed(gpa, io_opt, dir_path, .stage1, key, payload);
}

pub fn get_stage1(
    gpa: Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    key: Digest,
) Error!Stage1Lookup {
    assert(dir_path.len > 0);
    assert(key.len == 32);
    var reason: MissReason = .not_found;
    const raw = (try read_raw_entry(gpa, io_opt, dir_path, .stage1, key, &reason)) orelse
        return .{ .miss = reason };
    defer gpa.free(raw);
    const env = decode_envelope(raw, .stage1, key);
    const payload = switch (env) {
        .ok => |ok| ok.payload,
        .miss => |m| return .{ .miss = m },
    };
    const decoded = (try decode_stage1_payload(gpa, payload)) orelse
        return .{ .miss = .corrupt_payload };
    return .{ .hit = decoded };
}

pub fn put_stage2(
    gpa: Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    key: Digest,
    entry: *const Stage2Entry,
) Error!WriteStatus {
    assert(dir_path.len > 0);
    assert(key.len == 32);
    if (comptime is_wasm) return .disabled_wasm;
    const payload = try encode_stage2_payload(gpa, entry);
    defer gpa.free(payload);
    return write_atomic_framed(gpa, io_opt, dir_path, .stage2, key, payload);
}

pub fn get_stage2(
    gpa: Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    key: Digest,
) Error!Stage2Lookup {
    assert(dir_path.len > 0);
    assert(key.len == 32);
    var reason: MissReason = .not_found;
    const raw = (try read_raw_entry(gpa, io_opt, dir_path, .stage2, key, &reason)) orelse
        return .{ .miss = reason };
    defer gpa.free(raw);
    const env = decode_envelope(raw, .stage2, key);
    const payload = switch (env) {
        .ok => |ok| ok.payload,
        .miss => |m| return .{ .miss = m },
    };
    const decoded = (try decode_stage2_payload(gpa, payload)) orelse
        return .{ .miss = .corrupt_payload };
    return .{ .hit = decoded };
}

const PruneItem = struct {
    name: []const u8,
    size: u64,
    mtime_ns: i96,
    generation: u64,
};

fn less_prune_item(_: void, a: PruneItem, b: PruneItem) bool {
    assert(a.name.len > 0);
    assert(b.name.len > 0);
    if (a.mtime_ns != b.mtime_ns) return a.mtime_ns < b.mtime_ns;
    if (a.generation != b.generation) return a.generation < b.generation;
    return std.mem.order(u8, a.name, b.name) == .lt;
}

fn read_header_generation(io: std.Io, dir: std.Io.Dir, name: []const u8) u64 {
    assert(name.len > 0);
    if (comptime is_wasm) return 0;
    var f = dir.openFile(io, name, .{}) catch return 0;
    defer f.close(io);
    var hdr: [32]u8 = undefined;
    const n = f.readPositionalAll(io, &hdr, 0) catch return 0;
    if (n < 24 or !std.mem.eql(u8, hdr[0..8], &cache_magic)) return 0;
    const gen = std.mem.readInt(u64, hdr[16..24], .little);
    assert(n <= hdr.len);
    return gen;
}

/// Evicts oldest cache entries (by mtime, breaking same-tick ties by monotonic
/// write generation) until remaining entries <= `max_entries` AND remaining
/// bytes <= `max_bytes`. No-op on freestanding WASM.
pub fn prune_cache(
    gpa: Allocator,
    io_opt: ?std.Io,
    dir_path: []const u8,
    max_entries: u32,
    max_bytes: u64,
) Error!PruneStats {
    assert(dir_path.len > 0);
    if (comptime is_wasm) return .{};
    const io = io_opt orelse return .{};
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return .{};
    defer dir.close(io);

    var items: std.ArrayList(PruneItem) = .empty;
    defer {
        for (items.items) |it| gpa.free(it.name);
        items.deinit(gpa);
    }
    var total_bytes: u64 = 0;
    var iter = dir.iterate();
    while (iter.next(io) catch null) |ent| {
        if (ent.kind != .file) continue;
        if (!std.mem.endsWith(u8, ent.name, ".tgrc")) continue;
        const st = dir.statFile(io, ent.name, .{}) catch continue;
        const gen = read_header_generation(io, dir, ent.name);
        try items.append(gpa, .{
            .name = try gpa.dupe(u8, ent.name),
            .size = st.size,
            .mtime_ns = st.mtime.nanoseconds,
            .generation = gen,
        });
        total_bytes += st.size;
    }
    std.mem.sort(PruneItem, items.items, {}, less_prune_item);
    var rem_entries: u32 = @intCast(items.items.len);
    var rem_bytes: u64 = total_bytes;
    var removed_entries: u32 = 0;
    var removed_bytes: u64 = 0;
    for (items.items) |it| {
        if (rem_entries <= max_entries and rem_bytes <= max_bytes) break;
        dir.deleteFile(io, it.name) catch continue;
        rem_entries -= 1;
        rem_bytes -= it.size;
        removed_entries += 1;
        removed_bytes += it.size;
    }
    assert(rem_entries + removed_entries == items.items.len);
    return .{
        .entries_removed = removed_entries,
        .bytes_removed = removed_bytes,
        .entries_remaining = rem_entries,
        .bytes_remaining = rem_bytes,
    };
}

// ==================================================================== Unit Tests

const testing = std.testing;
const module_loader = @import("module_loader.zig");
const general_bfs = @import("general_bfs.zig");

const spec_base =
    \\---- MODULE CacheCounter ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\Next == (x < 3 /\ x' = x + 1 /\ y' = y) \/ (y < 2 /\ y' = y + 1 /\ x' = x)
    \\Safe == x <= 3 /\ y <= 2
    \\SafeAlt == x + y <= 5
    \\Tight == x <= 1
    \\====
;

const spec_edited_inv =
    \\---- MODULE CacheCounter ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\Next == (x < 3 /\ x' = x + 1 /\ y' = y) \/ (y < 2 /\ y' = y + 1 /\ x' = x)
    \\Safe == x <= 1
    \\SafeAlt == x + y <= 5
    \\Tight == x <= 1
    \\====
;

const spec_edited_next =
    \\---- MODULE CacheCounter ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\Next == (x < 4 /\ x' = x + 1 /\ y' = y) \/ (y < 2 /\ y' = y + 1 /\ x' = x)
    \\Safe == x <= 3 /\ y <= 2
    \\====
;

const cfg_safe =
    \\INIT Init
    \\NEXT Next
    \\INVARIANT Safe
;

const cfg_tight =
    \\INIT Init
    \\NEXT Next
    \\INVARIANT Tight
;

const cfg_safe_alt =
    \\INIT Init
    \\NEXT Next
    \\INVARIANT SafeAlt
;

fn test_build_env(
    gpa: Allocator,
    io: std.Io,
    strings: *intern.StringPool,
    store: *ast.AstStore,
    cfg: *ast.CfgSpec,
    env: *ModelEnv,
    tla_src: []const u8,
    cfg_src: []const u8,
) !void {
    try strings.init_in_place(gpa);
    errdefer strings.deinit(gpa);
    ast.AstStore.init_in_place(store);
    errdefer store.deinit(gpa);
    ast.CfgSpec.init_in_place(cfg);
    errdefer cfg.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    var loaded: module_loader.Loaded = undefined;
    try module_loader.load_source(gpa, io, strings, store, tla_src, &loaded, &diag);
    const root = loaded.root;
    loaded.deinit(gpa);
    try cfg_parser.parse(gpa, strings, cfg_src, cfg);
    var err_txt: std.ArrayList(u8) = .empty;
    defer err_txt.deinit(gpa);
    try eval.ModelEnv.init_in_place_seeded(env, gpa, strings, store, root, cfg, &err_txt, io, null);
}

test "cache: BLAKE3 key canonicalization, Stage 1 invalidation, and Stage 2 invariance" {
    const gpa = testing.allocator;
    const mods_ab = [_]ModuleSlice{
        .{ .name = "B", .bytes = spec_base },
        .{ .name = "A", .bytes = "---- MODULE A ----\n====" },
    };
    const mods_ba = [_]ModuleSlice{
        .{ .name = "A", .bytes = "---- MODULE A ----\n====" },
        .{ .name = "B", .bytes = spec_base },
    };
    const k_ab = try compute_keys(gpa, &.{ .modules = &mods_ab, .cfg_bytes = cfg_safe });
    const k_ba = try compute_keys(gpa, &.{ .modules = &mods_ba, .cfg_bytes = cfg_safe });
    try testing.expect(digest_eql(k_ab.stage1, k_ba.stage1));
    try testing.expect(digest_eql(k_ab.stage2, k_ba.stage2));
    try testing.expect(digest_eql(k_ab.invariants, k_ba.invariants));

    const mod_base = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const k_safe = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_safe });
    const k_tight = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_tight });
    // Editing INVARIANT in .cfg invalidates Stage 1 and invariants hash, but HITS Stage 2!
    try testing.expect(!digest_eql(k_safe.stage1, k_tight.stage1));
    try testing.expect(!digest_eql(k_safe.invariants, k_tight.invariants));
    try testing.expect(digest_eql(k_safe.stage2, k_tight.stage2));

    // Editing only an invariant body in .tla also invalidates Stage 1 but HITS Stage 2!
    const mod_inv = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_edited_inv }};
    const k_inv_edit = try compute_keys(gpa, &.{ .modules = &mod_inv, .cfg_bytes = cfg_safe });
    try testing.expect(!digest_eql(k_safe.stage1, k_inv_edit.stage1));
    try testing.expect(!digest_eql(k_safe.invariants, k_inv_edit.invariants));
    try testing.expect(digest_eql(k_safe.stage2, k_inv_edit.stage2));

    // Editing Next invalidates BOTH Stage 1 and Stage 2!
    const mod_next = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_edited_next }};
    const k_next_edit = try compute_keys(gpa, &.{ .modules = &mod_next, .cfg_bytes = cfg_safe });
    try testing.expect(!digest_eql(k_safe.stage1, k_next_edit.stage1));
    try testing.expect(!digest_eql(k_safe.stage2, k_next_edit.stage2));

    // Changing semantics options invalidates Stage 1.
    const k_por = try compute_keys(gpa, &.{
        .modules = &mod_base,
        .cfg_bytes = cfg_safe,
        .options = .{ .por = true },
    });
    try testing.expect(!digest_eql(k_safe.stage1, k_por.stage1));
    try testing.expect(!digest_eql(k_safe.stage2, k_por.stage2));

    const k_w4 = try compute_keys(gpa, &.{
        .modules = &mod_base,
        .cfg_bytes = cfg_safe,
        .options = .{ .workers = 4 },
    });
    try testing.expect(!digest_eql(k_safe.stage1, k_w4.stage1));
    try testing.expect(!digest_eql(k_safe.stage2, k_w4.stage2));
}

test "cache: per-invariant closure digests and Stage 2 deadlock keying" {
    const gpa = testing.allocator;
    const src_a =
        \\---- MODULE D ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Lim == 2
        \\A == x <= Lim
        \\B == x >= 0
        \\====
    ;
    const src_b = "---- MODULE D ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\n" ++
        "Next == x' = (x + 1) % 3\nLim == 3\nA == x <= Lim\nB == x >= 0\n====";
    const cfg = "INIT Init\nNEXT Next\nINVARIANT A\nINVARIANT B\n";
    const ma = [_]ModuleSlice{.{ .name = "D", .bytes = src_a }};
    const mb = [_]ModuleSlice{.{ .name = "D", .bytes = src_b }};
    const da = try compute_invariant_digests(gpa, &.{ .modules = &ma, .cfg_bytes = cfg });
    defer free_invariant_digests(gpa, da);
    const db = try compute_invariant_digests(gpa, &.{ .modules = &mb, .cfg_bytes = cfg });
    defer free_invariant_digests(gpa, db);
    try testing.expectEqual(@as(usize, 2), da.len);
    try testing.expectEqualStrings("A", da[0].name);
    // Editing Lim (reachable from A only) changes A's digest and leaves B's alone.
    try testing.expect(!digest_eql(da[0].digest, db[0].digest));
    try testing.expect(digest_eql(da[1].digest, db[1].digest));
    // Effective deadlock checking is part of the Stage 2 (state space) key.
    const k_dl = try compute_keys(gpa, &.{ .modules = &ma, .cfg_bytes = cfg });
    const k_nodl = try compute_keys(gpa, &.{
        .modules = &ma,
        .cfg_bytes = cfg,
        .options = .{ .check_deadlock = false },
    });
    try testing.expect(!digest_eql(k_dl.stage2, k_nodl.stage2));
}

test "cache: Stage 1 put/get hit/miss and .tla/.cfg invalidation" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(dir);

    const mod_base = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const keys = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_safe });
    const miss0 = try get_stage1(gpa, io, dir, keys.stage1);
    try testing.expectEqual(MissReason.not_found, miss0.miss);

    var entry: Stage1Entry = .{
        .status = .invariant,
        .generated = 24,
        .distinct = 12,
        .depth = 5,
        .init_generated = 1,
        .init_distinct = 1,
        .violated_name = try gpa.dupe(u8, "Tight"),
        .message = try gpa.dupe(u8, "Invariant Tight violated."),
        .trace_summary = try gpa.dupe(u8, "State 1: x = 0"),
        .invariants_hash = keys.invariants,
    };
    defer entry.deinit(gpa);

    const ws = try put_stage1(gpa, io, dir, keys.stage1, &entry);
    try testing.expectEqual(WriteStatus.written, ws);

    const hit_res = try get_stage1(gpa, io, dir, keys.stage1);
    var got = switch (hit_res) {
        .hit => |e| e,
        .miss => return error.UnexpectedMiss,
    };
    defer got.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, got.status);
    try testing.expectEqual(@as(u64, 24), got.generated);
    try testing.expectEqual(@as(u64, 12), got.distinct);
    try testing.expectEqual(@as(u32, 5), got.depth);
    try testing.expectEqualStrings("Tight", got.violated_name.?);
    try testing.expectEqualStrings("State 1: x = 0", got.trace_summary.?);
    try testing.expect(digest_eql(keys.invariants, got.invariants_hash));

    // Edited .cfg produces a clean Stage 1 miss.
    const keys_edit = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_tight });
    const miss_edit = try get_stage1(gpa, io, dir, keys_edit.stage1);
    try testing.expectEqual(MissReason.not_found, miss_edit.miss);
}

test "cache: Stage 2 invariant-only edit re-checks cached states without re-running BFS" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(dir);

    // 1. First run: BFS explores Counter with Safe invariant and populates Stage 2 cache.
    var s1: intern.StringPool = undefined;
    var ast1: ast.AstStore = undefined;
    var cfg1: ast.CfgSpec = undefined;
    var env1: ModelEnv = undefined;
    try test_build_env(gpa, io, &s1, &ast1, &cfg1, &env1, spec_base, cfg_safe);
    defer {
        env1.deinit();
        cfg1.deinit(gpa);
        ast1.deinit(gpa);
        s1.deinit(gpa);
    }
    var bfs_rows: std.ArrayList(ValueId) = .empty;
    defer bfs_rows.deinit(gpa);
    var bfs_res = try general_bfs.run_general_bfs_with_rows(
        gpa,
        &env1,
        .{ .check_deadlock = false },
        null,
        &bfs_rows,
    );
    defer bfs_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, bfs_res.status);
    try testing.expectEqual(@as(u64, 12), bfs_res.distinct);

    const mod_base = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const keys_safe = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_safe });
    var st2 = try Stage2Entry.from_rows(gpa, &env1, .{
        .generated = bfs_res.generated,
        .distinct = bfs_res.distinct,
        .depth = bfs_res.depth,
        .init_generated = bfs_res.init_generated,
        .init_distinct = bfs_res.init_distinct,
    }, bfs_rows.items, &.{});
    defer st2.deinit(gpa);
    try testing.expectEqual(
        WriteStatus.written,
        try put_stage2(gpa, io, dir, keys_safe.stage2, &st2),
    );

    // 2. Edit cfg to INVARIANT Tight -> Stage 1 misses, Stage 2 HITS, finds violation!
    const keys_tight = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_tight });
    try testing.expect(!digest_eql(keys_safe.stage1, keys_tight.stage1));
    try testing.expect(digest_eql(keys_safe.stage2, keys_tight.stage2));

    var s2: intern.StringPool = undefined;
    var ast2: ast.AstStore = undefined;
    var cfg2: ast.CfgSpec = undefined;
    var env2: ModelEnv = undefined;
    try test_build_env(gpa, io, &s2, &ast2, &cfg2, &env2, spec_base, cfg_tight);
    defer {
        env2.deinit();
        cfg2.deinit(gpa);
        ast2.deinit(gpa);
        s2.deinit(gpa);
    }
    var hit2 = switch (try get_stage2(gpa, io, dir, keys_tight.stage2)) {
        .hit => |e| e,
        .miss => return error.UnexpectedMiss,
    };
    defer hit2.deinit(gpa);

    var recheck_bad = (try recheck_invariants_from_stage2(gpa, &env2, &hit2)) orelse
        return error.UnexpectedNull;
    defer recheck_bad.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, recheck_bad.status);
    try testing.expectEqualStrings("Tight", recheck_bad.violated_name.?);
    try testing.expectEqual(@as(u64, 12), recheck_bad.distinct);

    // 3. Edit cfg to INVARIANT SafeAlt -> Stage 2 HITS and passes directly!
    var s3: intern.StringPool = undefined;
    var ast3: ast.AstStore = undefined;
    var cfg3: ast.CfgSpec = undefined;
    var env3: ModelEnv = undefined;
    try test_build_env(gpa, io, &s3, &ast3, &cfg3, &env3, spec_base, cfg_safe_alt);
    defer {
        env3.deinit();
        cfg3.deinit(gpa);
        ast3.deinit(gpa);
        s3.deinit(gpa);
    }
    var recheck_ok = (try recheck_invariants_from_stage2(gpa, &env3, &hit2)) orelse
        return error.UnexpectedNull;
    defer recheck_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, recheck_ok.status);
    try testing.expectEqual(@as(u64, 12), recheck_ok.distinct);
}

test "cache: corrupt checksum, truncated, and tampered files recover as clean miss" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(dir);

    const mod_base = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const keys = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_safe });
    var entry: Stage1Entry = .{ .status = .ok, .generated = 10, .distinct = 5, .depth = 3 };
    defer entry.deinit(gpa);
    try testing.expectEqual(WriteStatus.written, try put_stage1(gpa, io, dir, keys.stage1, &entry));

    var nb: [80]u8 = undefined;
    const fname = entry_filename(&nb, .stage1, keys.stage1);
    const full = try join_path(gpa, dir, fname);
    defer gpa.free(full);

    // 1. Flip a byte inside the payload -> BLAKE3 footer detects corruption -> clean miss.
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, full, gpa, .limited(max_cache_file_bytes));
    defer gpa.free(raw);
    raw[envelope_header_len] ^= 0xff;
    {
        var f = try std.Io.Dir.cwd().createFile(io, full, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, raw, 0);
    }
    const bad_mac = try get_stage1(gpa, io, dir, keys.stage1);
    try testing.expectEqual(MissReason.corrupt_checksum, bad_mac.miss);

    // 2. Truncate file -> clean miss.
    {
        var f = try std.Io.Dir.cwd().createFile(io, full, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, raw[0..20], 0);
    }
    const trunc = try get_stage1(gpa, io, dir, keys.stage1);
    try testing.expectEqual(MissReason.corrupt_truncated, trunc.miss);

    // 3. In-memory envelope mismatch checks (WASM-safe too).
    const other_key = [_]u8{0xab} ** 32;
    const good_env = try encode_envelope(gpa, .stage1, keys.stage1, 1, "abc");
    defer gpa.free(good_env);
    try testing.expectEqual(
        MissReason.corrupt_key_mismatch,
        decode_envelope(good_env, .stage1, other_key).miss,
    );
    try testing.expectEqual(
        MissReason.corrupt_kind,
        decode_envelope(good_env, .stage2, keys.stage1).miss,
    );
}

test "cache: bounded pruning evicts oldest entries by entry count and byte budget" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(dir);

    var keys: [5]Digest = undefined;
    var i: u8 = 0;
    while (i < 5) : (i += 1) {
        Blake3.hash(&[_]u8{ 'k', i }, &keys[i], .{});
        var e: Stage1Entry = .{
            .status = .ok,
            .generated = 100 + i,
            .distinct = 50 + i,
            .depth = i,
            .message = try std.fmt.allocPrint(gpa, "entry-{d}-padding-payload-data", .{i}),
        };
        defer e.deinit(gpa);
        try testing.expectEqual(WriteStatus.written, try put_stage1(gpa, io, dir, keys[i], &e));
    }

    // Prune down to max 3 entries -> oldest 2 (keys[0], keys[1]) evicted.
    const st1 = try prune_cache(gpa, io, dir, 3, 1024 * 1024);
    try testing.expectEqual(@as(u32, 2), st1.entries_removed);
    try testing.expectEqual(@as(u32, 3), st1.entries_remaining);
    try testing.expectEqual(MissReason.not_found, (try get_stage1(gpa, io, dir, keys[0])).miss);
    try testing.expectEqual(MissReason.not_found, (try get_stage1(gpa, io, dir, keys[1])).miss);
    var kept2 = (try get_stage1(gpa, io, dir, keys[4])).hit;
    defer kept2.deinit(gpa);
    try testing.expectEqual(@as(u64, 104), kept2.generated);

    // Prune further by byte budget down to one entry size -> 2 more evicted, 1 newest kept.
    const one_entry_budget = st1.bytes_remaining / 3;
    const st2 = try prune_cache(gpa, io, dir, 100, one_entry_budget);
    try testing.expectEqual(@as(u32, 2), st2.entries_removed);
    try testing.expectEqual(@as(u32, 1), st2.entries_remaining);
    try testing.expect(st2.bytes_remaining <= one_entry_budget);
    var newest = (try get_stage1(gpa, io, dir, keys[4])).hit;
    defer newest.deinit(gpa);
    try testing.expectEqual(@as(u64, 104), newest.generated);
}

test "cache: Stage 2 hits when invariant body is edited inside .tla and catches violation" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(dir);

    var s1: intern.StringPool = undefined;
    var ast1: ast.AstStore = undefined;
    var cfg1: ast.CfgSpec = undefined;
    var env1: ModelEnv = undefined;
    try test_build_env(gpa, io, &s1, &ast1, &cfg1, &env1, spec_base, cfg_safe);
    defer {
        env1.deinit();
        cfg1.deinit(gpa);
        ast1.deinit(gpa);
        s1.deinit(gpa);
    }
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var bfs_res = try general_bfs.run_general_bfs_with_rows(
        gpa,
        &env1,
        .{ .check_deadlock = false },
        null,
        &rows,
    );
    defer bfs_res.deinit(gpa);
    const m_base = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const k_base = try compute_keys(gpa, &.{ .modules = &m_base, .cfg_bytes = cfg_safe });
    var st2 = try Stage2Entry.from_rows(gpa, &env1, .{
        .generated = bfs_res.generated,
        .distinct = bfs_res.distinct,
        .depth = bfs_res.depth,
        .init_generated = bfs_res.init_generated,
        .init_distinct = bfs_res.init_distinct,
    }, rows.items, &.{});
    defer st2.deinit(gpa);
    try testing.expectEqual(
        WriteStatus.written,
        try put_stage2(gpa, io, dir, k_base.stage2, &st2),
    );

    // Edit Safe body in .tla from x <= 3 /\ y <= 2 to x <= 1 -> Stage 2 key still matches!
    const m_edit = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_edited_inv }};
    const k_edit = try compute_keys(gpa, &.{ .modules = &m_edit, .cfg_bytes = cfg_safe });
    try testing.expect(!digest_eql(k_base.stage1, k_edit.stage1));
    try testing.expect(digest_eql(k_base.stage2, k_edit.stage2));

    var hit = (try get_stage2(gpa, io, dir, k_edit.stage2)).hit;
    defer hit.deinit(gpa);

    var s2: intern.StringPool = undefined;
    var ast2: ast.AstStore = undefined;
    var cfg2: ast.CfgSpec = undefined;
    var env2: ModelEnv = undefined;
    try test_build_env(gpa, io, &s2, &ast2, &cfg2, &env2, spec_edited_inv, cfg_safe);
    defer {
        env2.deinit();
        cfg2.deinit(gpa);
        ast2.deinit(gpa);
        s2.deinit(gpa);
    }
    var recheck = (try recheck_invariants_from_stage2(gpa, &env2, &hit)) orelse
        return error.UnexpectedNull;
    defer recheck.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, recheck.status);
    try testing.expectEqualStrings("Safe", recheck.violated_name.?);
}

test "cache: Stage1 CheckResult conversion, Stage2 row decode, and corrupt payload safety" {
    const gpa = testing.allocator;
    const sem = SemanticsOptions.from_check_options(.{
        .workers = 2,
        .check_deadlock = false,
        .por = true,
        .symbolic = true,
    }, true, false);
    try testing.expectEqual(@as(u32, 2), sem.workers);
    try testing.expect(!sem.check_deadlock);
    try testing.expect(sem.symmetry and sem.por and sem.symbolic);

    var orig: types.CheckResult = .{
        .status = .deadlock,
        .generated = 50,
        .distinct = 25,
        .depth = 6,
        .init_generated = 2,
        .init_distinct = 1,
        .message = try gpa.dupe(u8, "Deadlock reached."),
    };
    defer orig.deinit(gpa);
    const inv_h = [_]u8{0x42} ** 32;
    var st1 = try Stage1Entry.from_check_result(gpa, &orig, inv_h);
    defer st1.deinit(gpa);
    const enc = try encode_stage1_payload(gpa, &st1);
    defer gpa.free(enc);
    var dec = (try decode_stage1_payload(gpa, enc)) orelse return error.UnexpectedNull;
    defer dec.deinit(gpa);
    var round = try dec.to_check_result(gpa);
    defer round.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.deadlock, round.status);
    try testing.expectEqual(@as(u64, 50), round.generated);
    try testing.expectEqualStrings("Deadlock reached.", round.message.?);

    // Corrupt stage1/stage2 payloads return null cleanly without leaks.
    try testing.expect((try decode_stage1_payload(gpa, enc[0..5])) == null);
    try testing.expect((try decode_stage2_payload(gpa, "bad")) == null);
}

test "cache: AST hash distinguishes EXCEPT record field edits and quantifier bound variable swaps" {
    const gpa = testing.allocator;
    const cfg_rec = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const rec_b =
        \\---- MODULE RecEdit ----
        \\EXTENDS Naturals
        \\VARIABLE r
        \\Init == r = [a |-> 0, b |-> 0]
        \\Next == r' = [r EXCEPT !.b = 1]
        \\Inv == r.a = 0
        \\====
    ;
    const rec_a =
        \\---- MODULE RecEdit ----
        \\EXTENDS Naturals
        \\VARIABLE r
        \\Init == r = [a |-> 0, b |-> 0]
        \\Next == r' = [r EXCEPT !.a = 1]
        \\Inv == r.a = 0
        \\====
    ;
    const mb = [_]ModuleSlice{.{ .name = "RecEdit", .bytes = rec_b }};
    const ma = [_]ModuleSlice{.{ .name = "RecEdit", .bytes = rec_a }};
    const kb = try compute_keys(gpa, &.{ .modules = &mb, .cfg_bytes = cfg_rec });
    const ka = try compute_keys(gpa, &.{ .modules = &ma, .cfg_bytes = cfg_rec });
    try testing.expect(!digest_eql(kb.stage2, ka.stage2));

    const cfg_q = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const q1 =
        \\---- MODULE QuantSwap ----
        \\EXTENDS Naturals
        \\VARIABLE y
        \\Init == y = 0
        \\Next == y' = 1
        \\Inv == \A a \in {1, 2} : \A b \in {0, 1} : a > y - 1 \/ a > 0
        \\====
    ;
    const q2 =
        \\---- MODULE QuantSwap ----
        \\EXTENDS Naturals
        \\VARIABLE y
        \\Init == y = 0
        \\Next == y' = 1
        \\Inv == \A b \in {1, 2} : \A a \in {0, 1} : a > y - 1 \/ a > 0
        \\====
    ;
    const mq1 = [_]ModuleSlice{.{ .name = "QuantSwap", .bytes = q1 }};
    const mq2 = [_]ModuleSlice{.{ .name = "QuantSwap", .bytes = q2 }};
    const d1 = try compute_invariant_digests(gpa, &.{ .modules = &mq1, .cfg_bytes = cfg_q });
    defer free_invariant_digests(gpa, d1);
    const d2 = try compute_invariant_digests(gpa, &.{ .modules = &mq2, .cfg_bytes = cfg_q });
    defer free_invariant_digests(gpa, d2);
    try testing.expectEqual(@as(usize, 1), d1.len);
    try testing.expectEqual(@as(usize, 1), d2.len);
    try testing.expect(!digest_eql(d1[0].digest, d2[0].digest));
}

test "cache: fp_index, sim_seed_set, sim_seed, sim_aril, and workers change Stage 1 & Stage 2" {
    const gpa = testing.allocator;
    const mod = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const base = try compute_keys(gpa, &.{ .modules = &mod, .cfg_bytes = cfg_safe });

    const variants = [_]SemanticsOptions{
        .{ .workers = 2 },
        .{ .fp_index = 1 },
        .{ .sim_seed_set = true },
        .{ .sim_seed = 42 },
        .{ .sim_aril = 7 },
    };
    for (variants) |opt| {
        const k = try compute_keys(gpa, &.{
            .modules = &mod,
            .cfg_bytes = cfg_safe,
            .options = opt,
        });
        try testing.expect(!digest_eql(base.stage1, k.stage1));
        try testing.expect(!digest_eql(base.stage2, k.stage2));
    }
    const seed_a = try compute_keys(gpa, &.{
        .modules = &mod,
        .cfg_bytes = cfg_safe,
        .options = .{ .sim_seed_set = true, .sim_seed = 11, .sim_aril = 3 },
    });
    const seed_b = try compute_keys(gpa, &.{
        .modules = &mod,
        .cfg_bytes = cfg_safe,
        .options = .{ .sim_seed_set = true, .sim_seed = 12, .sim_aril = 3 },
    });
    const aril_b = try compute_keys(gpa, &.{
        .modules = &mod,
        .cfg_bytes = cfg_safe,
        .options = .{ .sim_seed_set = true, .sim_seed = 11, .sim_aril = 4 },
    });
    try testing.expect(!digest_eql(seed_a.stage1, seed_b.stage1));
    try testing.expect(!digest_eql(seed_a.stage2, seed_b.stage2));
    try testing.expect(!digest_eql(seed_a.stage1, aril_b.stage1));
    try testing.expect(!digest_eql(seed_a.stage2, aril_b.stage2));
}

test "cache: compute_miss_keys matches compute_keys and compute_invariant_digests" {
    const gpa = testing.allocator;
    const mod = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const in: KeyInput = .{ .modules = &mod, .cfg_bytes = cfg_safe };
    const all = try compute_keys(gpa, &in);
    const s1 = try compute_stage1_key(gpa, &in);
    try testing.expect(digest_eql(all.stage1, s1));

    var miss_s2 = try compute_miss_keys(gpa, &in, true);
    defer miss_s2.deinit(gpa);
    try testing.expect(digest_eql(all.stage2, miss_s2.stage2));
    try testing.expect(digest_eql(all.invariants, miss_s2.invariants));
    const direct_digs = try compute_invariant_digests(gpa, &in);
    defer free_invariant_digests(gpa, direct_digs);
    try testing.expectEqual(direct_digs.len, miss_s2.inv_digests.len);
    for (direct_digs, miss_s2.inv_digests) |a, b| {
        try testing.expectEqualStrings(a.name, b.name);
        try testing.expect(digest_eql(a.digest, b.digest));
    }

    var miss_no_s2 = try compute_miss_keys(gpa, &in, false);
    defer miss_no_s2.deinit(gpa);
    try testing.expect(digest_eql(all.invariants, miss_no_s2.invariants));
    try testing.expectEqual(@as(usize, 0), miss_no_s2.inv_digests.len);

    // Unparseable module still produces matching raw fallback keys without crashing.
    const raw_mod = [_]ModuleSlice{.{ .name = "Bad", .bytes = "---- MODULE Bad ----\nInit == (" }};
    const bad_in: KeyInput = .{ .modules = &raw_mod, .cfg_bytes = cfg_safe };
    const bad_all = try compute_keys(gpa, &bad_in);
    var bad_miss = try compute_miss_keys(gpa, &bad_in, true);
    defer bad_miss.deinit(gpa);
    try testing.expect(digest_eql(bad_all.stage2, bad_miss.stage2));
    try testing.expect(digest_eql(bad_all.invariants, bad_miss.invariants));
    try testing.expectEqual(@as(usize, 0), bad_miss.inv_digests.len);
}

test "cache: Stage 1 structured liveness and result metadata round-trip and validation" {
    const gpa = testing.allocator;
    const inv_h = [_]u8{0x7a} ** 32;
    const loops = [_]?i64{ 1, -1, null };
    for (loops) |lt| {
        var orig: types.CheckResult = .{
            .status = .property,
            .generated = 15,
            .distinct = 6,
            .queue = 2,
            .depth = 4,
            .init_generated = 1,
            .init_distinct = 1,
            .loop_to = lt,
            .outdegree = .{ .min = 1, .avg = 2, .p95 = 3, .max = 3 },
            .used_bitpack = true,
            .por_active = true,
            .por_components = 2,
            .por_invisible = 1,
            .por_ample_commits = 9,
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = 7,
            .auto_sym_active = true,
            .auto_sym_blocks = 1,
            .auto_sym_elems = 4,
            .violated_name = try gpa.dupe(u8, "EventuallyDone"),
            .message = try gpa.dupe(u8, "Temporal property EventuallyDone was violated."),
            .trace_text = try gpa.dupe(u8, "State 1: x = 0\nBack to state 2:"),
        };
        defer orig.deinit(gpa);
        var s1 = try Stage1Entry.from_check_result(gpa, &orig, inv_h);
        defer s1.deinit(gpa);
        const enc = try encode_stage1_payload(gpa, &s1);
        defer gpa.free(enc);
        var dec = (try decode_stage1_payload(gpa, enc)) orelse return error.UnexpectedNull;
        defer dec.deinit(gpa);
        var round = try dec.to_check_result(gpa);
        defer round.deinit(gpa);

        try testing.expectEqual(lt, round.loop_to);
        try testing.expectEqual(@as(u64, 2), round.queue);
        try testing.expectEqual(orig.outdegree, round.outdegree);
        try testing.expect(round.used_bitpack);
        try testing.expect(round.por_active);
        try testing.expectEqual(@as(u16, 2), round.por_components);
        try testing.expectEqual(@as(u16, 1), round.por_invisible);
        try testing.expectEqual(@as(u64, 9), round.por_ample_commits);
        try testing.expect(round.symbolic_active);
        try testing.expect(!round.symbolic_proved);
        try testing.expectEqual(@as(u32, 7), round.symbolic_k);
        try testing.expect(round.auto_sym_active);
        try testing.expectEqual(@as(u16, 1), round.auto_sym_blocks);
        try testing.expectEqual(@as(u16, 4), round.auto_sym_elems);
        try testing.expectEqualStrings("EventuallyDone", round.violated_name.?);
        try testing.expectEqualStrings("State 1: x = 0\nBack to state 2:", round.trace_text.?);
    }

    // Invalid loop_to tag or loop_to < -1 or outdegree.min > max rejects cleanly.
    var sample: types.CheckResult = .{ .status = .property, .loop_to = 0 };
    var s1_bad = try Stage1Entry.from_check_result(gpa, &sample, inv_h);
    defer s1_bad.deinit(gpa);
    const enc_bad = try encode_stage1_payload(gpa, &s1_bad);
    defer gpa.free(enc_bad);
    // has_loop_to sits right after status(1)+flags(1)+eval_code(4)+3*u64(24)+depth(4)+2*u64(16)=50.
    enc_bad[50] = 2;
    try testing.expect((try decode_stage1_payload(gpa, enc_bad)) == null);
    enc_bad[50] = 1;
    std.mem.writeInt(i64, enc_bad[51..59], -2, .little);
    try testing.expect((try decode_stage1_payload(gpa, enc_bad)) == null);
}

test "cache: Stage 2 handles CONSTANT without EXTENDS and multi-module sibling edits" {
    const gpa = testing.allocator;
    const c_spec_a =
        \\---- MODULE ConstOnly ----
        \\CONSTANT N
        \\VARIABLE x
        \\Init == x = N
        \\Next == x' = x
        \\Inv == x = 1
        \\====
    ;
    const c_cfg = "CONSTANT N = 1\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const mc = [_]ModuleSlice{.{ .name = "ConstOnly", .bytes = c_spec_a }};
    const kc = try compute_keys(gpa, &.{ .modules = &mc, .cfg_bytes = c_cfg });
    try testing.expect(!digest_eql(kc.stage1, kc.stage2));

    const multi_a =
        \\---- MODULE Main ----
        \\EXTENDS Sub
        \\VARIABLE x
        \\Init == x = StepVal
        \\Next == x' = x
        \\Inv == x >= 0
        \\====
        \\---- MODULE Sub ----
        \\StepVal == 0
        \\====
    ;
    const multi_b =
        \\---- MODULE Main ----
        \\EXTENDS Sub
        \\VARIABLE x
        \\Init == x = StepVal
        \\Next == x' = x
        \\Inv == x >= 0
        \\====
        \\---- MODULE Sub ----
        \\StepVal == 1
        \\====
    ;
    const cfg_m = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const mma = [_]ModuleSlice{.{ .name = "Main", .bytes = multi_a }};
    const mmb = [_]ModuleSlice{.{ .name = "Main", .bytes = multi_b }};
    const kma = try compute_keys(gpa, &.{ .modules = &mma, .cfg_bytes = cfg_m });
    const kmb = try compute_keys(gpa, &.{ .modules = &mmb, .cfg_bytes = cfg_m });
    try testing.expect(!digest_eql(kma.stage1, kmb.stage1));
    try testing.expect(!digest_eql(kma.stage2, kmb.stage2));
}
