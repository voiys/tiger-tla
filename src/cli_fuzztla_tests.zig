//! FuzzTLA generic-checker contract probes (exit codes 0/12/11/13 and exact TLC statistics line).
//! Absorbed from the retired `tools/fuzztla/run_upstream_check.sh` wrapper.

const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const main = @import("main.zig");
const tiger_tla = @import("tiger_tla_internal");

const ProbeCase = struct {
    name: []const u8,
    want_exit: u8,
    check_deadlock: bool,
    init: []const u8,
    next: []const u8,
    inv: []const u8,
    liveness: ?[]const u8 = null,
};

fn consume_digits(line: []const u8, pos: *usize) bool {
    assert(pos.* <= line.len);
    const start = pos.*;
    while (pos.* < line.len and std.ascii.isDigit(line[pos.*])) : (pos.* += 1) {}
    assert(pos.* >= start);
    return pos.* > start;
}

fn consume_lit(line: []const u8, pos: *usize, lit: []const u8) bool {
    assert(pos.* <= line.len);
    assert(lit.len > 0);
    if (!std.mem.startsWith(u8, line[pos.*..], lit)) return false;
    pos.* += lit.len;
    return true;
}

fn consume_states_word(line: []const u8, pos: *usize) bool {
    assert(pos.* <= line.len);
    if (consume_lit(line, pos, " states ")) return true;
    const ok = consume_lit(line, pos, " state ");
    assert(pos.* <= line.len);
    return ok;
}

/// True when any line of `out` matches TLC's exact statistics line regex:
/// `^[0-9]+ states? generated, [0-9]+ distinct states? found, [0-9]+ states? left on queue\.$`
pub fn has_tlc_stats_line(out: []const u8) bool {
    assert(out.len <= 16 * 1024 * 1024);
    var lines = std.mem.splitScalar(u8, out, '\n');
    var seen_any = false;
    while (lines.next()) |raw| {
        seen_any = true;
        const line = std.mem.trimEnd(u8, raw, "\r");
        var pos: usize = 0;
        if (!consume_digits(line, &pos)) continue;
        if (!consume_states_word(line, &pos)) continue;
        if (!consume_lit(line, &pos, "generated, ")) continue;
        if (!consume_digits(line, &pos)) continue;
        if (!consume_lit(line, &pos, " distinct")) continue;
        if (!consume_states_word(line, &pos)) continue;
        if (!consume_lit(line, &pos, "found, ")) continue;
        if (!consume_digits(line, &pos)) continue;
        if (!consume_states_word(line, &pos)) continue;
        if (!consume_lit(line, &pos, "left on queue.")) continue;
        if (pos == line.len) return true;
    }
    assert(seen_any or out.len == 0);
    return false;
}

fn run_probe(gpa: std.mem.Allocator, case: ProbeCase) !void {
    assert(case.name.len > 0);
    assert(case.init.len > 0);
    var tio = tiger_tla.test_support.TmpIo.init(gpa);
    defer tio.deinit();
    const tla = try std.fmt.allocPrint(
        gpa,
        \\---- MODULE FuzzInput ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == {s}
        \\Next == {s}
        \\Spec == Init /\ [][Next]_x
        \\Inv == {s}
        \\{s}{s}
        \\====
        \\
    ,
        .{
            case.init,
            case.next,
            case.inv,
            if (case.liveness != null) "Liveness == " else "",
            case.liveness orelse "",
        },
    );
    defer gpa.free(tla);
    const cfg = try std.fmt.allocPrint(
        gpa,
        "SPECIFICATION Spec\nINVARIANT Inv\n{s}",
        .{if (case.liveness != null) "PROPERTY Liveness\n" else ""},
    );
    defer gpa.free(cfg);
    try tio.write_file("FuzzInput.tla", tla);
    try tio.write_file("FuzzInput.cfg", cfg);
    const tla_p = try tio.join(gpa, "FuzzInput.tla");
    defer gpa.free(tla_p);
    const cfg_p = try tio.join(gpa, "FuzzInput.cfg");
    defer gpa.free(cfg_p);
    var argv_buf: [6][]const u8 = undefined;
    var argc: usize = 0;
    argv_buf[argc] = "-workers";
    argc += 1;
    argv_buf[argc] = "1";
    argc += 1;
    if (!case.check_deadlock) {
        argv_buf[argc] = "-deadlock";
        argc += 1;
    }
    argv_buf[argc] = "-config";
    argc += 1;
    argv_buf[argc] = cfg_p;
    argc += 1;
    argv_buf[argc] = tla_p;
    argc += 1;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const got = try main.run_cli(
        gpa,
        main.test_env(tio.io()),
        argv_buf[0..argc],
        main.pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(case.want_exit, got);
    try testing.expect(has_tlc_stats_line(aw.written()));
}

test "fuzztla contract: has_tlc_stats_line accepts singular/plural and rejects drift" {
    try testing.expect(has_tlc_stats_line(
        "hdr\n6 states generated, 5 distinct states found, 0 states left on queue.\nfoot",
    ));
    try testing.expect(has_tlc_stats_line(
        "1 state generated, 1 distinct state found, 0 state left on queue.\r\n",
    ));
    try testing.expect(!has_tlc_stats_line(
        "6 states generated, 5 distinct states found, 0 states left on queue",
    ));
    try testing.expect(!has_tlc_stats_line(
        "6,000 states generated, 5 distinct states found, 0 states left on queue.",
    ));
    try testing.expect(!has_tlc_stats_line(""));
}

test "fuzztla contract: pass, safety, deadlock, and liveness probes" {
    const cases = [_]ProbeCase{
        .{
            .name = "pass",
            .want_exit = 0,
            .check_deadlock = false,
            .init = "x = 0",
            .next = "x' = (x + 1) % 5",
            .inv = "x < 5",
        },
        .{
            .name = "safety",
            .want_exit = 12,
            .check_deadlock = false,
            .init = "x = 0",
            .next = "x' = x + 1",
            .inv = "x < 3",
        },
        .{
            .name = "deadlock",
            .want_exit = 11,
            .check_deadlock = true,
            .init = "x = 0",
            .next = "x < 2 /\\ x' = x + 1",
            .inv = "TRUE",
        },
        .{
            .name = "liveness",
            .want_exit = 13,
            .check_deadlock = false,
            .init = "x = 0",
            .next = "x' = (x + 1) % 3",
            .inv = "TRUE",
            .liveness = "<>(x = 2)",
        },
    };
    for (cases) |case| try run_probe(testing.allocator, case);
}
