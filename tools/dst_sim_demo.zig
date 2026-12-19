//! Live Deterministic Simulation Testing (DST) demo & online oracle benchmark.
//!
//! Imports ONLY the public `tiger_tla` facade:
//!   1. Prepares a 2-module distributed leader-lease TLA+ spec once
//!      (`LeaseTypes` + `LeaseProto`).
//!   2. Opens one `TraceSession` and drives a deterministic PRNG simulator across N seeds
//!      x S steps, pushing every state transition online via `session.push()` and calling
//!      `session.reset()` between seeds to reuse session buffers with zero sustained RSS growth.
//!   3. Injects a minority-quorum leader promotion bug on a known step and verifies the online
//!      oracle halts on that exact step with structured variable diffs.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const ttla = @import("tiger_tla");

const types_mod =
    \\---- MODULE LeaseTypes ----
    \\EXTENDS Integers, FiniteSets
    \\Nodes == {0, 1, 2}
    \\MaxEpoch == 6
    \\Quorum(S) == Cardinality(S) >= 2
    \\====
;

const proto_mod =
    \\---- MODULE LeaseProto ----
    \\EXTENDS Integers, FiniteSets, LeaseTypes
    \\VARIABLES epoch, leader, votes, committed
    \\Init == epoch = 0 /\ leader = -1 /\ votes = {} /\ committed = 0
    \\StartElection(n) ==
    \\    /\ epoch < MaxEpoch
    \\    /\ epoch' = epoch + 1
    \\    /\ leader' = -1
    \\    /\ votes' = {n}
    \\    /\ committed' = committed
    \\CastVote(n) ==
    \\    /\ leader = -1
    \\    /\ n \notin votes
    \\    /\ votes' = votes \union {n}
    \\    /\ UNCHANGED <<epoch, leader, committed>>
    \\BecomeLeader(n) ==
    \\    /\ leader = -1
    \\    /\ n \in votes
    \\    /\ Quorum(votes)
    \\    /\ leader' = n
    \\    /\ UNCHANGED <<epoch, votes, committed>>
    \\Commit ==
    \\    /\ leader /= -1
    \\    /\ committed < epoch
    \\    /\ committed' = committed + 1
    \\    /\ UNCHANGED <<epoch, leader, votes>>
    \\StepDown ==
    \\    /\ leader /= -1
    \\    /\ leader' = -1
    \\    /\ votes' = {}
    \\    /\ UNCHANGED <<epoch, committed>>
    \\Next ==
    \\    \/ (\E n \in Nodes : StartElection(n) \/ CastVote(n) \/ BecomeLeader(n))
    \\    \/ Commit
    \\    \/ StepDown
    \\Safety == (leader /= -1 => Quorum(votes)) /\ committed <= epoch
    \\====
;

const cfg_text = "INIT Init\nNEXT Next\nINVARIANT Safety\n";

const max_epoch: i32 = 6;

const SimState = struct {
    epoch: i32 = 0,
    leader: i32 = -1,
    votes_mask: u8 = 0,
    committed: i32 = 0,

    fn vote_count(self: SimState) u32 {
        assert(self.votes_mask <= 0x07);
        return @popCount(self.votes_mask);
    }

    fn format_obs(self: SimState, buf: []u8) []const u8 {
        assert(buf.len >= 128);
        assert(self.votes_mask <= 0x07);
        var votes_buf: [16]u8 = undefined;
        var vpos: usize = 0;
        var n: u3 = 0;
        while (n < 3) : (n += 1) {
            if ((self.votes_mask & (@as(u8, 1) << n)) != 0) {
                if (vpos > 0) {
                    votes_buf[vpos] = ',';
                    vpos += 1;
                }
                votes_buf[vpos] = '0' + @as(u8, n);
                vpos += 1;
            }
        }
        return std.fmt.bufPrint(
            buf,
            "{{\"epoch\":{d},\"leader\":{d},\"votes\":{{\"$set\":[{s}]}},\"committed\":{d}}}",
            .{ self.epoch, self.leader, votes_buf[0..vpos], self.committed },
        ) catch unreachable;
    }

    fn step_random(self: *SimState, rng: std.Random) void {
        assert(self.votes_mask <= 0x07);
        assert(self.committed <= self.epoch);
        const MoveKind = enum { elect, vote, become_leader, commit, step_down };
        var moves: [5]MoveKind = undefined;
        var count: usize = 0;
        if (self.epoch < max_epoch) {
            moves[count] = .elect;
            count += 1;
        }
        if (self.leader == -1 and self.votes_mask != 0x07) {
            moves[count] = .vote;
            count += 1;
        }
        if (self.leader == -1 and self.vote_count() >= 2) {
            moves[count] = .become_leader;
            count += 1;
        }
        if (self.leader != -1 and self.committed < self.epoch) {
            moves[count] = .commit;
            count += 1;
        }
        if (self.leader != -1) {
            moves[count] = .step_down;
            count += 1;
        }
        assert(count > 0);
        switch (moves[rng.uintLessThan(usize, count)]) {
            .elect => {
                const n = rng.uintLessThan(u3, 3);
                self.epoch += 1;
                self.leader = -1;
                self.votes_mask = @as(u8, 1) << n;
            },
            .vote => {
                var n = rng.uintLessThan(u3, 3);
                while ((self.votes_mask & (@as(u8, 1) << n)) != 0) : (n = (n + 1) % 3) {}
                self.votes_mask |= @as(u8, 1) << n;
            },
            .become_leader => {
                var n = rng.uintLessThan(u3, 3);
                while ((self.votes_mask & (@as(u8, 1) << n)) == 0) : (n = (n + 1) % 3) {}
                self.leader = @intCast(n);
            },
            .commit => self.committed += 1,
            .step_down => {
                self.leader = -1;
                self.votes_mask = 0;
            },
        }
    }
};

const RssStats = struct {
    vm_rss_kib: u64 = 0,
    vm_hwm_kib: u64 = 0,
};

fn read_linux_rss(io: std.Io) RssStats {
    if (comptime builtin.target.os.tag != .linux) return .{};
    var buf: [4096]u8 = undefined;
    const f = std.Io.Dir.openFileAbsolute(io, "/proc/self/status", .{}) catch return .{};
    defer f.close(io);
    const n = f.readPositionalAll(io, &buf, 0) catch return .{};
    var out: RssStats = .{};
    var it = std.mem.splitScalar(u8, buf[0..n], '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "VmRSS:")) {
            out.vm_rss_kib = parse_kib(line["VmRSS:".len..]);
        } else if (std.mem.startsWith(u8, line, "VmHWM:")) {
            out.vm_hwm_kib = parse_kib(line["VmHWM:".len..]);
        }
    }
    return out;
}

fn parse_kib(tail: []const u8) u64 {
    const trimmed = std.mem.trim(u8, tail, " \t\r\n");
    var end: usize = 0;
    while (end < trimmed.len and std.ascii.isDigit(trimmed[end])) : (end += 1) {}
    if (end == 0) return 0;
    return std.fmt.parseInt(u64, trimmed[0..end], 10) catch 0;
}

fn run_seed(sess: *ttla.TraceSession, seed: u64, steps: u32) !u64 {
    assert(steps >= 1);
    try sess.reset();
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var sim: SimState = .{};
    var buf: [160]u8 = undefined;

    var init_res = try sess.push(sim.format_obs(&buf));
    defer init_res.deinit();
    if (init_res.status != .ok or init_res.step != 1) return error.UnexpectedInitialDivergence;

    var s: u32 = 0;
    while (s < steps) : (s += 1) {
        sim.step_random(rng);
        var step_res = try sess.push(sim.format_obs(&buf));
        defer step_res.deinit();
        if (step_res.status != .ok or step_res.step != s + 2) {
            return error.UnexpectedStepDivergence;
        }
    }
    return @as(u64, steps) + 1;
}

fn verify_bug_detection(sess: *ttla.TraceSession) !void {
    try sess.reset();
    var sim: SimState = .{};
    var buf: [160]u8 = undefined;

    var r1 = try sess.push(sim.format_obs(&buf));
    defer r1.deinit();
    if (r1.status != .ok) return error.UnexpectedBugSetup;

    // Step 2: node 0 starts election (epoch=1, votes={0}, leader=-1).
    sim.epoch = 1;
    sim.votes_mask = 0x01;
    var r2 = try sess.push(sim.format_obs(&buf));
    defer r2.deinit();
    if (r2.status != .ok) return error.UnexpectedBugSetup;

    // Step 3 (FAULT INJECTED): node 0 promotes itself to leader with only 1 vote (no quorum!).
    sim.leader = 0;
    var r3 = try sess.push(sim.format_obs(&buf));
    defer r3.deinit();
    if (r3.status != .diverged or r3.step != 3) return error.MissedInjectedBug;
    const fail = r3.failure orelse return error.MissingFailureDetails;
    if (fail.diffs.len == 0) return error.MissingDiffs;
    std.debug.print(
        "  fault-inject: caught minority-quorum leader bug at exact step {d} " ++
            "(diff: {s} expected={s} observed={s})\n",
        .{ r3.step, fail.diffs[0].variable, fail.diffs[0].expected, fail.diffs[0].observed },
    );
}

const Args = struct {
    seeds: u32,
    steps: u32,
};

fn parse_args(gpa: std.mem.Allocator, init: std.process.Init.Minimal) !Args {
    var out: Args = .{ .seeds = 1000, .steps = 10 };
    var args = try init.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--seeds")) {
            const v = args.next() orelse return error.MissingArg;
            out.seeds = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--steps")) {
            const v = args.next() orelse return error.MissingArg;
            out.steps = try std.fmt.parseInt(u32, v, 10);
        }
    }
    assert(out.seeds >= 1);
    assert(out.steps >= 1);
    return out;
}

const RunReport = struct {
    prep_us: i64,
    seeds: u32,
    steps: u32,
    total_pushes: u64,
    elapsed_ns: u64,
    rss_before: RssStats,
    rss_after: RssStats,
};

fn print_report(r: RunReport) void {
    assert(r.total_pushes >= 1);
    assert(r.elapsed_ns >= 1);
    const elapsed_f = @as(f64, @floatFromInt(r.elapsed_ns));
    const pushes_f = @as(f64, @floatFromInt(r.total_pushes));
    const ms = elapsed_f / 1_000_000.0;
    const us_per_push = elapsed_f / pushes_f / 1000.0;
    const pushes_per_sec = pushes_f / (elapsed_f / 1_000_000_000.0);
    const rss_delta: i64 = @as(i64, @intCast(r.rss_after.vm_rss_kib)) -
        @as(i64, @intCast(r.rss_before.vm_rss_kib));

    std.debug.print(
        "dst_sim_demo: prepare={d} us | {d} seeds x {d} steps ({d} pushes) in {d:.2} ms " ++
            "({d:.2} us/push, {d:.0} pushes/s) | " ++
            "RSS {d}->{d} KiB (delta {d} KiB, HWM {d} KiB)\n",
        .{
            r.prep_us,
            r.seeds,
            r.steps,
            r.total_pushes,
            ms,
            us_per_push,
            pushes_per_sec,
            r.rss_before.vm_rss_kib,
            r.rss_after.vm_rss_kib,
            rss_delta,
            r.rss_after.vm_hwm_kib,
        },
    );
}

pub fn main(init: std.process.Init.Minimal) !void {
    var debug_alloc: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    const use_debug = (builtin.mode == .debug);
    defer {
        if (use_debug) {
            const leak = debug_alloc.deinit();
            if (leak != 0) @panic("dst_sim_demo leaked memory");
        }
    }
    const gpa = if (use_debug) debug_alloc.allocator() else std.heap.smp_allocator;

    const cli = try parse_args(gpa, init);
    const seeds = cli.seeds;
    const steps = cli.steps;
    assert(seeds >= 1);
    assert(steps >= 1);
    var io_threaded: std.Io.Threaded = .init(gpa, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();

    const ws: ttla.Workspace = .{
        .root = .{ .name = "LeaseProto", .bytes = proto_mod },
        .modules = &.{.{ .name = "LeaseTypes", .bytes = types_mod }},
        .config = cfg_text,
    };

    const t_prep0 = std.Io.Timestamp.now(io, .awake);
    const model = switch (try ttla.prepare(gpa, ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            defer diag.deinit();
            std.debug.print("prepare rejected: {s}\n", .{diag.message});
            return error.PrepareFailed;
        },
    };
    defer model.deinit();
    const prep_ns = t_prep0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    const prep_us = @divTrunc(prep_ns, 1000);
    const sess = try model.startTraceSession(.{});
    defer sess.deinit();

    // Warm 10 seeds to settle allocator slabs before RSS delta check.
    var w: u32 = 0;
    while (w < 10) : (w += 1) _ = try run_seed(sess, 900_000 + w, steps);

    const rss_before = read_linux_rss(io);
    const t0 = std.Io.Timestamp.now(io, .awake);
    var total_pushes: u64 = 0;
    var seed: u32 = 0;
    while (seed < seeds) : (seed += 1) {
        total_pushes += try run_seed(sess, 1 + seed, steps);
    }
    assert(total_pushes == @as(u64, seeds) * (@as(u64, steps) + 1));
    const t_end = t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    const elapsed_ns: u64 = @intCast(@max(1, t_end));
    const rss_after = read_linux_rss(io);

    print_report(.{
        .prep_us = @intCast(prep_us),
        .seeds = seeds,
        .steps = steps,
        .total_pushes = total_pushes,
        .elapsed_ns = elapsed_ns,
        .rss_before = rss_before,
        .rss_after = rss_after,
    });
    try verify_bug_detection(sess);
    std.debug.print("dst_sim_demo PASS\n", .{});
}
