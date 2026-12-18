//! Parallel tool execution: one thread per task, each with a private `Job`.
//!
//! A task may chain one `then` task that runs on the same thread only when the head
//! succeeded (used by self-test so the zlinter build never races its own canary).

const std = @import("std");
const proc = @import("proc.zig");
const assert = std.debug.assert;
const Job = proc.Job;

/// Inputs for a tool function; unused fields stay at their defaults.
pub const Args = struct {
    files: []const []const u8 = &.{},
    work_root: []const u8 = "",
};

pub const RunFn = *const fn (job: *Job, args: *const Args) anyerror!bool;

const skipped_note = "skipped: zlinter tests failed";

pub const Task = struct {
    name: []const u8,
    run: RunFn,
    args: *const Args,
    job: Job,
    then: ?*Task = null,
    is_child: bool = false,
    ok: bool = false,
    ms: i64 = 0,
    err: ?anyerror = null,
    ran: bool = false,

    pub fn init(ctx: *const proc.Ctx, name: []const u8, run: RunFn, args: *const Args) Task {
        assert(name.len > 0);
        assert(ctx.root.len > 0);
        return .{ .name = name, .run = run, .args = args, .job = Job.init(ctx) };
    }

    pub fn deinit(self: *Task) void {
        assert(self.name.len > 0);
        assert(self.ran or self.ms == 0);
        self.job.deinit();
    }

    /// Everything the tool wrote (or its failure message).
    pub fn output(self: *const Task) []const u8 {
        assert(self.name.len > 0);
        return self.job.out.items;
    }

    fn execute(self: *Task) void {
        assert(!self.ran);
        assert(self.name.len > 0);
        const start = proc.nowMs(self.job.ctx.io);
        self.ran = true;
        if (self.run(&self.job, self.args)) |ok| {
            self.ok = ok;
        } else |err| {
            self.ok = false;
            if (err != error.ToolFailure) self.err = err;
        }
        self.ms = proc.nowMs(self.job.ctx.io) - start;
    }

    fn skip(self: *Task) void {
        assert(!self.ran);
        assert(self.job.out.items.len == 0);
        self.ran = true;
        self.ok = false;
        self.job.out.appendSlice(self.job.alloc(), skipped_note) catch |err| {
            self.err = err;
        };
    }

    fn work(self: *Task) void {
        assert(!self.is_child);
        assert(self.then == null or self.then.?.is_child);
        self.execute();
        const next = self.then orelse return;
        if (self.ok) next.execute() else next.skip();
    }
};

/// Run every non-child task on its own thread and wait for all of them.
pub fn runAll(tasks: []Task) !void {
    assert(tasks.len > 0);
    assert(tasks.len < 64);
    var threads: [64]?std.Thread = @splat(null);
    var failure: ?anyerror = null;
    for (tasks, 0..) |*t, i| {
        if (t.is_child) continue;
        threads[i] = std.Thread.spawn(.{}, Task.work, .{t}) catch |err| {
            failure = err;
            break;
        };
    }
    for (threads[0..tasks.len]) |maybe| {
        if (maybe) |th| th.join();
    }
    if (failure) |err| return err;
}

/// Link `child` behind `head`: it runs only if `head` passes, on the same thread.
pub fn chain(head: *Task, child: *Task) void {
    assert(head != child);
    assert(head.then == null);
    child.is_child = true;
    head.then = child;
}

fn okTool(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    assert(job.out.items.len == 0);
    try job.say("fine", .{});
    return true;
}

fn failTool(job: *Job, args: *const Args) anyerror!bool {
    assert(args.work_root.len == 0);
    assert(job.out.items.len == 0);
    return job.fail("tool broke: {d}", .{7});
}

fn flagTool(job: *Job, args: *const Args) anyerror!bool {
    assert(args.files.len == 0);
    assert(job.out.items.len == 0);
    try job.say("no", .{});
    return false;
}

test "tasks run in parallel, chain only on success, and report failures" {
    var env = std.process.Environ.Map.init(std.testing.allocator);
    defer env.deinit();
    const ctx: proc.Ctx = .{
        .gpa = std.testing.allocator,
        .io = std.testing.io,
        .environ = &env,
        .root = "/tmp",
    };
    const args: Args = .{};
    var tasks = [_]Task{
        Task.init(&ctx, "ok", okTool, &args),
        Task.init(&ctx, "child-of-ok", okTool, &args),
        Task.init(&ctx, "fail", failTool, &args),
        Task.init(&ctx, "child-of-fail", okTool, &args),
        Task.init(&ctx, "false", flagTool, &args),
    };
    defer for (&tasks) |*t| t.deinit();
    chain(&tasks[0], &tasks[1]);
    chain(&tasks[2], &tasks[3]);
    try runAll(&tasks);
    try std.testing.expect(tasks[0].ok and tasks[1].ok);
    try std.testing.expectEqualStrings("fine", tasks[1].output());
    try std.testing.expect(!tasks[2].ok);
    try std.testing.expectEqualStrings("tool broke: 7", tasks[2].output());
    try std.testing.expect(!tasks[3].ok);
    try std.testing.expectEqualStrings(skipped_note, tasks[3].output());
    try std.testing.expect(!tasks[4].ok and tasks[4].err == null);
}
