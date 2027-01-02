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

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const Blake3 = std.crypto.hash.Blake3;
const cache_bundle = @import("cache_bundle.zig");
const cache_codec = @import("cache_codec.zig");
const cache_hash = @import("cache_hash.zig");
const cache_types = @import("cache_types.zig");

const Allocator = std.mem.Allocator;
const max_cache_path_bytes = cache_types.max_cache_path_bytes;
const envelope_overhead = cache_types.envelope_overhead;
const hash_u8 = cache_hash.hash_u8;
const hash_u32 = cache_hash.hash_u32;
const hash_bytes = cache_hash.hash_bytes;
const sorted_modules = cache_hash.sorted_modules;
const hash_stage1_options = cache_hash.hash_stage1_options;
const hash_stage2_options = cache_hash.hash_stage2_options;
const hash_sorted_clauses = cache_hash.hash_sorted_clauses;
const ParsedBundle = cache_bundle.ParsedBundle;

pub const is_wasm = cache_types.is_wasm;
pub const Error = cache_types.Error;
pub const Digest = cache_types.Digest;
pub const cache_magic = cache_types.cache_magic;
pub const cache_format_version = cache_types.cache_format_version;
pub const default_build_version = cache_types.default_build_version;
pub const envelope_header_len = cache_types.envelope_header_len;
pub const max_cache_file_bytes = cache_types.max_cache_file_bytes;
pub const EntryKind = cache_types.EntryKind;
pub const MissReason = cache_types.MissReason;
pub const WriteStatus = cache_types.WriteStatus;
pub const ModuleSlice = cache_types.ModuleSlice;
pub const SemanticsOptions = cache_types.SemanticsOptions;
pub const KeyInput = cache_types.KeyInput;
pub const CacheKeys = cache_types.CacheKeys;
pub const MissKeys = cache_types.MissKeys;
pub const Stage1Entry = cache_types.Stage1Entry;
pub const Stage2Meta = cache_types.Stage2Meta;
pub const Stage2Entry = cache_types.Stage2Entry;
pub const Stage1Lookup = cache_types.Stage1Lookup;
pub const Stage2Lookup = cache_types.Stage2Lookup;
pub const EnvelopeResult = cache_types.EnvelopeResult;
pub const PruneStats = cache_types.PruneStats;
pub const digest_hex = cache_types.digest_hex;
pub const digest_eql = cache_types.digest_eql;
pub const entry_filename = cache_types.entry_filename;
pub const InvariantDigest = cache_types.InvariantDigest;
pub const free_invariant_digests = cache_types.free_invariant_digests;

pub const encode_envelope = cache_codec.encode_envelope;
pub const decode_envelope = cache_codec.decode_envelope;
pub const encode_stage1_payload = cache_codec.encode_stage1_payload;
pub const decode_stage1_payload = cache_codec.decode_stage1_payload;
pub const encode_stage2_payload = cache_codec.encode_stage2_payload;
pub const decode_stage2_payload = cache_codec.decode_stage2_payload;
pub const recheck_invariants_from_stage2 = cache_codec.recheck_invariants_from_stage2;
pub const recheck_invariants_from_stage2_masked = cache_codec.recheck_invariants_from_stage2_masked;
pub const vars_match = cache_codec.vars_match;

var write_generation: std.atomic.Value(u64) = .init(1);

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
        try parsed.hash_reachable_closure(gpa, &h, null);
    }
    var out: Digest = undefined;
    h.final(&out);
    return out;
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
        try parsed.hash_reachable_closure(gpa, &h, sid);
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

// ==================================================================== Atomic Disk I/O & Eviction

fn next_generation() u64 {
    const gen = write_generation.fetchAdd(1, .monotonic);
    assert(gen >= 1);
    assert(gen < std.math.maxInt(u64));
    return gen;
}

fn process_pid_tag(io: std.Io) u64 {
    if (comptime is_wasm) return 0;
    if (comptime builtin.target.os.tag == .linux) {
        const raw = std.os.linux.getpid();
        assert(raw >= 0);
        return @intCast(raw);
    }
    if (comptime builtin.target.os.tag.isDarwin()) {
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

pub fn join_path(gpa: Allocator, dir: []const u8, name: []const u8) Error![]u8 {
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
    @import("mem_util.zig").ensure_dir_path(io, dir_path) catch return .io_error;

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

/// The `put`/`get` pair of one cache stage: `Entry` encoded with `encode`, read back with `decode`.
fn StageIo(
    comptime kind: EntryKind,
    Entry: type,
    Lookup: type,
    comptime encode: anytype,
    comptime decode: anytype,
) type {
    return struct {
        fn put(
            gpa: Allocator,
            io_opt: ?std.Io,
            dir_path: []const u8,
            key: Digest,
            entry: *const Entry,
        ) Error!WriteStatus {
            assert(dir_path.len > 0);
            assert(key.len == 32);
            if (comptime is_wasm) return .disabled_wasm;
            const payload = try encode(gpa, entry);
            defer gpa.free(payload);
            return write_atomic_framed(gpa, io_opt, dir_path, kind, key, payload);
        }

        fn get(gpa: Allocator, io_opt: ?std.Io, dir_path: []const u8, key: Digest) Error!Lookup {
            assert(dir_path.len > 0);
            assert(key.len == 32);
            var reason: MissReason = .not_found;
            const raw = (try read_raw_entry(gpa, io_opt, dir_path, kind, key, &reason)) orelse
                return .{ .miss = reason };
            defer gpa.free(raw);
            const payload = switch (decode_envelope(raw, kind, key)) {
                .ok => |ok| ok.payload,
                .miss => |m| return .{ .miss = m },
            };
            const decoded = (try decode(gpa, payload)) orelse return .{ .miss = .corrupt_payload };
            return .{ .hit = decoded };
        }
    };
}

const Stage1Io = StageIo(
    .stage1,
    Stage1Entry,
    Stage1Lookup,
    encode_stage1_payload,
    decode_stage1_payload,
);
const Stage2Io = StageIo(
    .stage2,
    Stage2Entry,
    Stage2Lookup,
    encode_stage2_payload,
    decode_stage2_payload,
);

pub const put_stage1 = Stage1Io.put;
pub const get_stage1 = Stage1Io.get;
pub const put_stage2 = Stage2Io.put;
pub const get_stage2 = Stage2Io.get;

const PruneItem = struct {
    name: []const u8,
    size: u64,
    mtime_ns: i96,
    generation: u64,
};

fn less_prune_mtime(_: void, a: PruneItem, b: PruneItem) bool {
    assert(a.name.len > 0);
    assert(b.name.len > 0);
    if (a.mtime_ns != b.mtime_ns) return a.mtime_ns < b.mtime_ns;
    return std.mem.order(u8, a.name, b.name) == .lt;
}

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

const CacheDirTotals = struct {
    entries: u32 = 0,
    bytes: u64 = 0,
};

fn scan_tgrc_dir(
    gpa: Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    items: ?*std.ArrayList(PruneItem),
) Error!CacheDirTotals {
    assert(!is_wasm);
    assert(items == null or items.?.items.len == 0);
    var totals: CacheDirTotals = .{};
    var iter = dir.iterate();
    while (iter.next(io) catch |err| switch (err) {
        error.AccessDenied,
        error.PermissionDenied,
        error.SystemResources,
        error.Unexpected,
        error.Canceled,
        => null,
    }) |ent| {
        if (ent.kind != .file) continue;
        if (!std.mem.endsWith(u8, ent.name, ".tgrc")) continue;
        const st = dir.statFile(io, ent.name, .{}) catch |err| switch (err) {
            else => null,
        } orelse continue;
        if (items) |list| {
            try list.append(gpa, .{
                .name = try gpa.dupe(u8, ent.name),
                .size = st.size,
                .mtime_ns = st.mtime.nanoseconds,
                .generation = 0,
            });
        }
        totals.entries += 1;
        totals.bytes += st.size;
    }
    assert(totals.entries <= std.math.maxInt(u32));
    return totals;
}

fn fill_tied_generations(io: std.Io, dir: std.Io.Dir, items: []PruneItem) void {
    assert(!is_wasm);
    assert(items.len <= std.math.maxInt(u32));
    var i: usize = 0;
    while (i < items.len) {
        var j = i + 1;
        while (j < items.len and items[j].mtime_ns == items[i].mtime_ns) : (j += 1) {}
        if (j - i > 1) {
            var k = i;
            while (k < j) : (k += 1) {
                items[k].generation = read_header_generation(io, dir, items[k].name);
            }
        }
        i = j;
    }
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

    // Fast path: stat-only count/size scan avoids opening files or allocating when under cap.
    const totals = try scan_tgrc_dir(gpa, io, dir, null);
    if (totals.entries <= max_entries and totals.bytes <= max_bytes) {
        return .{
            .entries_remaining = totals.entries,
            .bytes_remaining = totals.bytes,
        };
    }

    var items: std.ArrayList(PruneItem) = .empty;
    defer {
        for (items.items) |it| gpa.free(it.name);
        items.deinit(gpa);
    }
    const collected = try scan_tgrc_dir(gpa, io, dir, &items);
    const total_bytes = collected.bytes;
    std.mem.sort(PruneItem, items.items, {}, less_prune_mtime);
    fill_tied_generations(io, dir, items.items);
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

test {
    _ = @import("cache_tests_a.zig");
    _ = @import("cache_tests_b.zig");
}
