//! Architectural AST rules (`--mode arch-rules`):
//!   1. Zero-alloc hot-loop ban: forbids `<*gpa>.{alloc,create,append,ensureTotalCapacity}(...)`
//!      inside `src/*_vm_*.zig`, `src/*_worker*.zig`, and `src/general_bfs_compact_tbl.zig`,
//!      allowing `prepare_*`/`reserve_*` setup prefixes and shrink-only pinned setup functions.
//!   2. `.monotonic` CAS/RMW allowlist: requires an explicit allowlist entry linking to a `ttla`
//!      model spec and rationale for `.monotonic` `@cmpxchgStrong`/`@cmpxchgWeak`/`@atomicRmw`
//!      outside `test` blocks.
//!
//! Uses `std.zig.Ast` with iterative traversal (`xfile_ast.pushChildren`, zero recursion).

const std = @import("std");
const assert = std.debug.assert;
const proc = @import("proc.zig");
const xfile_ast = @import("xfile_ast.zig");
const Allocator = std.mem.Allocator;
const Ast = std.zig.Ast;
const Job = proc.Job;

const skip_dirs = [_][]const u8{ ".zig-cache", "zig-out", "zig-pkg", "node_modules", ".git" };
const max_report: usize = 30;
const alloc_methods = [_][]const u8{ "alloc", "create", "append", "ensureTotalCapacity" };
const atomic_builtins = [_][]const u8{ "@cmpxchgStrong", "@cmpxchgWeak", "@atomicRmw" };

pub const HotAllocPin = struct {
    path: []const u8,
    fn_name: []const u8,
    max_count: u32,
};

pub const MonotonicAllow = struct {
    path: []const u8,
    fn_name: []const u8,
    builtin: []const u8,
    max_count: u32,
    ttla_spec: []const u8,
    rationale: []const u8,
};

/// Shrink-only legacy setup/lazy-init allocations inside hot VM/worker/table modules.
pub const legacy_hot_alloc_pins = [_]HotAllocPin{
    .{ .path = "src/general_bfs_compact_tbl.zig", .fn_name = "alloc_zero_words", .max_count = 1 },
    .{
        .path = "src/general_bfs_worker_packed.zig",
        .fn_name = "ensure_seen_fp_cache",
        .max_count = 1,
    },
    .{ .path = "src/general_ir_vm_call.zig", .fn_name = "ensure_imp_memo", .max_count = 1 },
    .{ .path = "src/general_ir_vm_enabled.zig", .fn_name = "nested_vm_acquire", .max_count = 1 },
    .{ .path = "src/general_ir_vm_memo.zig", .fn_name = "ensure_inv_memo", .max_count = 1 },
    .{ .path = "src/general_ir_vm_memo.zig", .fn_name = "ensure_rec_memo", .max_count = 1 },
    .{ .path = "src/general_ir_vm_memo.zig", .fn_name = "ensure_rec_memo_pool", .max_count = 1 },
};

/// Explicit allowlist for every `.monotonic` CAS/RMW in `src/`.
/// `proofs/tla/CompactTableGuard.tla` covers the compact-table sites; GPU queue spec is tracked.
pub const monotonic_allowlist = [_]MonotonicAllow{
    .{
        .path = "src/general_bfs_compact_tbl.zig",
        .fn_name = "atomic_insert_direct",
        .builtin = "@atomicRmw",
        .max_count = 1,
        .ttla_spec = "proofs/tla/CompactTableGuard.tla",
        .rationale = "lower-sid owner claim via .Min inside current BFS level (no payload publish)",
    },
    .{
        .path = "src/general_bfs_compact_tbl.zig",
        .fn_name = "atomic_insert_direct",
        .builtin = "@cmpxchgWeak",
        .max_count = 1,
        .ttla_spec = "proofs/tla/CompactTableGuard.tla",
        .rationale = "empty direct slot claim; phase barrier orders visibility across BFS levels",
    },
    .{
        .path = "src/general_bfs_compact_tbl.zig",
        .fn_name = "claim_empty_hash_slot",
        .builtin = "@cmpxchgWeak",
        .max_count = 1,
        .ttla_spec = "proofs/tla/CompactTableGuard.tla",
        .rationale = "empty hash64 slot claim; phase barrier orders visibility across BFS levels",
    },
    .{
        .path = "src/general_bfs_compact_tbl.zig",
        .fn_name = "commit_slot_parallel",
        .builtin = "@cmpxchgStrong",
        .max_count = 2,
        .ttla_spec = "proofs/tla/CompactTableGuard.tla",
        .rationale = "winner transition to claimed_val after barrier; no dependent reads",
    },
    .{
        .path = "src/general_bfs_compact_tbl.zig",
        .fn_name = "match_hash_slot",
        .builtin = "@atomicRmw",
        .max_count = 1,
        .ttla_spec = "proofs/tla/CompactTableGuard.tla",
        .rationale = "lower-sid owner claim via .Min on matching hash64 key in current BFS level",
    },
    .{
        .path = "src/gpu_jit_rt_work.zig",
        .fn_name = "prep_worker",
        .builtin = "@atomicRmw",
        .max_count = 1,
        .ttla_spec = "pending: proofs/tla/GpuWorkQueue.tla",
        .rationale = "monotonic reservation counter fetch-add for disjoint output budget slices",
    },
    .{
        .path = "src/gpu_jit_rt_work.zig",
        .fn_name = "prep_worker",
        .builtin = "@cmpxchgStrong",
        .max_count = 1,
        .ttla_spec = "pending: proofs/tla/GpuWorkQueue.tla",
        .rationale = "one-way 0->1 grow stop flag transition polled monotonically by workers",
    },
    .{
        .path = "src/gpu_jit_rt_work.zig",
        .fn_name = "work_lanes",
        .builtin = "@atomicRmw",
        .max_count = 1,
        .ttla_spec = "pending: proofs/tla/GpuWorkQueue.tla",
        .rationale = "monotonic work-chunk cursor fetch-add for disjoint frontier index ranges",
    },
};

pub const Config = struct {
    hot_pins: []const HotAllocPin = &legacy_hot_alloc_pins,
    mono_allow: []const MonotonicAllow = &monotonic_allowlist,
};

fn isHotAllocFile(rel: []const u8) bool {
    assert(rel.len > 0);
    if (!std.mem.startsWith(u8, rel, "src/")) return false;
    if (std.mem.eql(u8, rel, "src/general_bfs_compact_tbl.zig")) return true;
    const base = std.fs.path.basename(rel);
    if (!std.mem.endsWith(u8, base, ".zig")) return false;
    return std.mem.indexOf(u8, base, "_vm_") != null or
        std.mem.indexOf(u8, base, "_worker") != null;
}

fn isSetupPrefix(fn_name: []const u8) bool {
    return std.mem.startsWith(u8, fn_name, "prepare_") or
        std.mem.startsWith(u8, fn_name, "reserve_");
}

fn isGpaReceiver(tree: Ast, node: Ast.Node.Index) bool {
    const tag = tree.nodeTag(node);
    const name = switch (tag) {
        .identifier => tree.tokenSlice(tree.nodeMainToken(node)),
        .field_access => tree.tokenSlice(tree.nodeData(node).node_and_token[1]),
        else => return false,
    };
    return std.mem.endsWith(u8, name, "gpa");
}

fn isAllocMethod(name: []const u8) bool {
    for (alloc_methods) |m| {
        if (std.mem.eql(u8, name, m)) return true;
    }
    return false;
}

fn isAtomicBuiltin(name: []const u8) bool {
    for (atomic_builtins) |b| {
        if (std.mem.eql(u8, name, b)) return true;
    }
    return false;
}

fn hasMonotonicArg(tree: Ast, params: []const Ast.Node.Index) bool {
    for (params) |p| {
        if (tree.nodeTag(p) != .enum_literal) continue;
        if (std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(p)), "monotonic")) return true;
    }
    return false;
}

fn lineOf(src: []const u8, offset: usize) u32 {
    assert(offset <= src.len);
    return @intCast(std.mem.count(u8, src[0..offset], "\n") + 1);
}

const State = struct {
    hot_counts: []u32,
    mono_counts: []u32,
    issues: std.ArrayList([]const u8) = .empty,
    hot_files: usize = 0,
    mono_files: usize = 0,
};

fn addIssue(a: Allocator, st: *State, comptime fmt: []const u8, args: anytype) !void {
    if (st.issues.items.len < max_report) {
        try st.issues.append(a, try std.fmt.allocPrint(a, fmt, args));
    } else {
        try st.issues.append(a, "");
    }
}

fn findHotPin(pins: []const HotAllocPin, rel: []const u8, fn_name: []const u8) ?usize {
    for (pins, 0..) |p, idx| {
        if (std.mem.eql(u8, p.path, rel) and std.mem.eql(u8, p.fn_name, fn_name)) return idx;
    }
    return null;
}

fn findMonoAllow(
    list: []const MonotonicAllow,
    rel: []const u8,
    fn_name: []const u8,
    builtin: []const u8,
) ?usize {
    for (list, 0..) |m, idx| {
        if (std.mem.eql(u8, m.path, rel) and
            std.mem.eql(u8, m.fn_name, fn_name) and
            std.mem.eql(u8, m.builtin, builtin))
        {
            return idx;
        }
    }
    return null;
}

const Frame = struct { node: Ast.Node.Index, fn_name: ?[]const u8 };

fn checkAllocCall(
    a: Allocator,
    cfg: Config,
    st: *State,
    rel: []const u8,
    src: [:0]const u8,
    tree: Ast,
    fn_name: []const u8,
    n: Ast.Node.Index,
) !void {
    var call_buf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&call_buf, n) orelse return;
    if (tree.nodeTag(call.ast.fn_expr) != .field_access) return;
    const recv, const mem_tok = tree.nodeData(call.ast.fn_expr).node_and_token;
    const method = tree.tokenSlice(mem_tok);
    if (!isAllocMethod(method) or !isGpaReceiver(tree, recv)) return;
    if (isSetupPrefix(fn_name)) return;
    const line = lineOf(src, tree.tokenStart(mem_tok));
    if (findHotPin(cfg.hot_pins, rel, fn_name)) |idx| {
        st.hot_counts[idx] += 1;
        if (st.hot_counts[idx] > cfg.hot_pins[idx].max_count) {
            try addIssue(
                a,
                st,
                "hot-alloc: {s}:{d} fn `{s}` grew past pinned count {d} ({s})",
                .{ rel, line, fn_name, cfg.hot_pins[idx].max_count, method },
            );
        }
        return;
    }
    try addIssue(
        a,
        st,
        "hot-alloc: {s}:{d} fn `{s}` calls gpa.{s} (use prepare_*/reserve_* setup)",
        .{ rel, line, fn_name, method },
    );
}

fn checkAtomicCall(
    a: Allocator,
    cfg: Config,
    st: *State,
    rel: []const u8,
    src: [:0]const u8,
    tree: Ast,
    fn_name: []const u8,
    n: Ast.Node.Index,
) !void {
    var buf: [2]Ast.Node.Index = undefined;
    const params = tree.builtinCallParams(&buf, n) orelse return;
    const mt = tree.nodeMainToken(n);
    const builtin = tree.tokenSlice(mt);
    if (!isAtomicBuiltin(builtin) or !hasMonotonicArg(tree, params)) return;
    const line = lineOf(src, tree.tokenStart(mt));
    if (findMonoAllow(cfg.mono_allow, rel, fn_name, builtin)) |idx| {
        st.mono_counts[idx] += 1;
        if (st.mono_counts[idx] > cfg.mono_allow[idx].max_count) {
            try addIssue(
                a,
                st,
                "monotonic-allowlist: {s}:{d} fn `{s}` {s} grew past allowlist count {d}",
                .{ rel, line, fn_name, builtin, cfg.mono_allow[idx].max_count },
            );
        }
        return;
    }
    try addIssue(
        a,
        st,
        "monotonic-allowlist: {s}:{d} fn `{s}` unallowlisted .monotonic {s} (needs ttla spec)",
        .{ rel, line, fn_name, builtin },
    );
}

fn scanFile(
    a: Allocator,
    cfg: Config,
    st: *State,
    rel: []const u8,
    src: [:0]const u8,
    check_hot: bool,
    check_mono: bool,
) !void {
    assert(check_hot or check_mono);
    const tree = try Ast.parse(a, src, .{});
    if (tree.errors.len > 0) return;
    if (check_hot) st.hot_files += 1;
    if (check_mono) st.mono_files += 1;
    var stack: std.ArrayList(Frame) = .empty;
    var kids: std.ArrayList(Ast.Node.Index) = .empty;
    var fn_buf: [1]Ast.Node.Index = undefined;
    try stack.append(a, .{ .node = .root, .fn_name = null });
    while (stack.pop()) |fr| {
        const tag = tree.nodeTag(fr.node);
        if (tag == .test_decl) continue;
        var next_fn = fr.fn_name;
        if (tag == .fn_decl) {
            const proto = tree.fullFnProto(&fn_buf, tree.nodeData(fr.node).node_and_node[0]);
            if (proto) |p| {
                if (p.name_token) |nt| next_fn = tree.tokenSlice(nt);
            }
            const body = tree.nodeData(fr.node).node_and_node[1];
            if (body != .root) try stack.append(a, .{ .node = body, .fn_name = next_fn });
            continue;
        }
        if (next_fn) |fn_name| {
            if (check_hot) {
                switch (tag) {
                    .call, .call_comma, .call_one, .call_one_comma => {
                        try checkAllocCall(a, cfg, st, rel, src, tree, fn_name, fr.node);
                    },
                    else => {},
                }
            }
            if (check_mono and xfile_ast.isImportTag(tag)) {
                try checkAtomicCall(a, cfg, st, rel, src, tree, fn_name, fr.node);
            }
        }
        kids.clearRetainingCapacity();
        try xfile_ast.pushChildren(a, tree, fr.node, &kids);
        for (kids.items) |k| try stack.append(a, .{ .node = k, .fn_name = next_fn });
    }
}

fn checkStaleEntries(a: Allocator, cfg: Config, st: *State) !void {
    assert(st.hot_counts.len == cfg.hot_pins.len);
    assert(st.mono_counts.len == cfg.mono_allow.len);
    for (cfg.hot_pins, st.hot_counts) |pin, count| {
        if (count == 0) {
            try addIssue(
                a,
                st,
                "stale hot-alloc pin: remove {s} `{s}` from legacy_hot_alloc_pins",
                .{ pin.path, pin.fn_name },
            );
        }
    }
    for (cfg.mono_allow, st.mono_counts) |m, count| {
        if (count == 0) {
            try addIssue(
                a,
                st,
                "stale monotonic allowlist: remove {s} `{s}` {s}",
                .{ m.path, m.fn_name, m.builtin },
            );
        }
    }
}

/// Run zero-alloc hot-loop ban + `.monotonic` CAS/RMW allowlist over `<work_root>/src`.
pub fn runWithConfig(job: *Job, work_root: []const u8, cfg: Config) !bool {
    assert(work_root.len > 0);
    assert(std.fs.path.isAbsolute(work_root));
    const a = job.alloc();
    const src_dir = try std.fs.path.join(a, &.{ work_root, "src" });
    const abs_files = try proc.listTree(job, src_dir, &.{".zig"}, &skip_dirs);
    var st: State = .{
        .hot_counts = try a.alloc(u32, cfg.hot_pins.len),
        .mono_counts = try a.alloc(u32, cfg.mono_allow.len),
    };
    @memset(st.hot_counts, 0);
    @memset(st.mono_counts, 0);
    for (abs_files) |abs| {
        const rel = abs[work_root.len + 1 ..];
        const raw = try proc.readFile(job, abs);
        const check_hot = isHotAllocFile(rel);
        const check_mono = std.mem.indexOf(u8, raw, "monotonic") != null and
            (std.mem.indexOf(u8, raw, "@cmpxchg") != null or
                std.mem.indexOf(u8, raw, "@atomicRmw") != null);
        if (!check_hot and !check_mono) continue;
        const src = try a.dupeSentinel(u8, raw, 0);
        try scanFile(a, cfg, &st, rel, src, check_hot, check_mono);
    }
    try checkStaleEntries(a, cfg, &st);
    if (st.issues.items.len > 0) {
        const shown = @min(st.issues.items.len, max_report);
        for (st.issues.items[0..shown]) |msg| try job.say("{s}\n", .{msg});
        if (st.issues.items.len > max_report) {
            try job.say("... and {d} more\n", .{st.issues.items.len - max_report});
        }
        try job.say(
            "arch_rules: {d} violation(s) ({d} hot files, {d} monotonic files)",
            .{ st.issues.items.len, st.hot_files, st.mono_files },
        );
        return false;
    }
    try job.say(
        "0 violation(s) ({d} hot files / {d} pins, {d} monotonic files / {d} entries)",
        .{ st.hot_files, cfg.hot_pins.len, st.mono_files, cfg.mono_allow.len },
    );
    return true;
}

pub fn run(job: *Job, work_root: []const u8) !bool {
    return runWithConfig(job, work_root, .{});
}

const Fixture = struct { rel: []const u8, src: []const u8 };

fn canaryCase(
    job: *Job,
    files: []const Fixture,
    cfg: Config,
    want_clean: bool,
    what: []const u8,
) !void {
    assert(files.len > 0);
    assert(what.len > 0);
    const tmp = try proc.makeTemp(job, "arch-rules-canary-");
    defer proc.removeTree(job, tmp);
    const a = job.alloc();
    for (files) |f| {
        const full = try std.fs.path.join(a, &.{ tmp, f.rel });
        try proc.makeParent(job, full);
        try proc.writeFile(job, full, f.src);
    }
    const clean = try runWithConfig(job, tmp, cfg);
    job.out.clearRetainingCapacity();
    if (clean != want_clean) return job.fail("arch_rules {s}", .{what});
}

pub fn canary(job: *Job) !bool {
    assert(job.ctx.root.len > 0);
    const empty_cfg: Config = .{ .hot_pins = &.{}, .mono_allow = &.{} };
    const clean = [_]Fixture{.{
        .rel = "src/foo_vm_loop.zig",
        .src =
        \\pub fn prepare_buf(gpa: anytype) !void { _ = try gpa.alloc(u8, 4); }
        \\pub fn reserve_buf(gpa: anytype) !void { _ = try gpa.ensureTotalCapacity(4); }
        \\pub fn cas_ok(p: *u32) void { _ = @cmpxchgStrong(u32, p, 0, 1, .acq_rel, .acquire); }
        \\test "t" { _ = try gpa.alloc(u8, 1); _ = @atomicRmw(u32, p, .Add, 1, .monotonic); }
        ,
    }};
    try canaryCase(job, &clean, empty_cfg, true, "false-positived clean fixture");

    const bad_alloc = [_]Fixture{.{
        .rel = "src/foo_worker_run.zig",
        .src = "pub fn step(self: anytype) !void { _ = try self.gpa.create(u32); }\n",
    }};
    try canaryCase(job, &bad_alloc, empty_cfg, false, "missed hot-loop gpa.create");

    const bad_mono = [_]Fixture{.{
        .rel = "src/bar.zig",
        .src = "pub fn bump(p: *u32) void {\n" ++
            "    _ = @cmpxchgWeak(\n        u32, p, 0, 1, .monotonic, .monotonic);\n}\n",
    }};
    try canaryCase(job, &bad_mono, empty_cfg, false, "missed multiline .monotonic cmpxchgWeak");

    const pin_cfg: Config = .{
        .hot_pins = &.{.{
            .path = "src/foo_worker_run.zig",
            .fn_name = "step",
            .max_count = 1,
        }},
        .mono_allow = &.{},
    };
    try canaryCase(job, &bad_alloc, pin_cfg, true, "failed pinned hot-alloc");
    try canaryCase(job, &clean, pin_cfg, false, "missed stale hot-alloc pin");

    try job.say("caught hot-alloc + multiline .monotonic CAS; allowed setup/acq_rel/tests", .{});
    return true;
}

test "tables are strictly sorted with non-empty ttla spec and rationale" {
    const hots: []const HotAllocPin = &legacy_hot_alloc_pins;
    for (hots, 0..) |h, idx| {
        try std.testing.expect(isHotAllocFile(h.path));
        try std.testing.expect(h.max_count > 0);
        if (idx > 0) {
            const p = hots[idx - 1];
            const ord = std.mem.order(u8, p.path, h.path);
            try std.testing.expect(
                ord == .lt or (ord == .eq and std.mem.lessThan(u8, p.fn_name, h.fn_name)),
            );
        }
    }
    const monos: []const MonotonicAllow = &monotonic_allowlist;
    for (monos, 0..) |m, idx| {
        try std.testing.expect(m.max_count > 0);
        try std.testing.expect(m.ttla_spec.len > 0);
        try std.testing.expect(m.rationale.len > 0);
        if (idx > 0) {
            const p = monos[idx - 1];
            const o1 = std.mem.order(u8, p.path, m.path);
            const o2 = std.mem.order(u8, p.fn_name, m.fn_name);
            try std.testing.expect(
                o1 == .lt or (o1 == .eq and (o2 == .lt or
                    (o2 == .eq and std.mem.lessThan(u8, p.builtin, m.builtin)))),
            );
        }
    }
}
