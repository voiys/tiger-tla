//! Local wall-clock offset for the timestamps in TLC-style output.
//!
//! TLC prints "Starting..." and "Finished ... at" in the JVM's local time zone. The CLI does
//! not link libc, so there is no localtime(3). Instead this module does what libc does:
//! read the TZif file named by TZ (or /etc/localtime) with std.tz, and evaluate the POSIX TZ
//! rule in its footer for instants after the last listed transition. A TZ value that names
//! no readable file is parsed as a POSIX TZ string. Windows asks the OS directly.
//!
//! Like libc, a zone that cannot be read or parsed means UTC. The offset only changes how
//! timestamps print, never what the checker computes.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;

const zoneinfo_dir = "/usr/share/zoneinfo/";
const tzif_size_max = 1 << 16;
/// Real zones stay within UTC-12 and UTC+14; POSIX caps a TZ offset at 24 hours.
const offset_abs_max = 24 * 3600;
const tz_env_len_max = 4096;

pub const Zone = struct {
    tzif: ?std.tz.Tz = null,
    rule: ?Rule = null,
    windows: bool = false,

    pub const utc: Zone = .{};

    /// Seconds east of UTC at the UTC instant `t`.
    pub fn offset(self: *const Zone, t: i64) i32 {
        assert(!(self.windows and self.tzif != null));
        assert(!(self.windows and self.rule != null));
        const result = self.offset_unchecked(t);
        assert(@abs(result) <= offset_abs_max);
        return result;
    }

    fn offset_unchecked(self: *const Zone, t: i64) i32 {
        assert(t > -(1 << 50));
        assert(t < 1 << 50);
        if (self.windows) return windows_offset();
        if (self.tzif) |tz| {
            const transitions = tz.transitions;
            assert(transitions.len == 0 or tz.timetypes.len > 0);
            if (transitions.len == 0) {
                if (self.rule) |rule| return rule.offset(t);
                if (tz.timetypes.len == 0) return 0;
                return tz.timetypes[0].offset;
            }
            // RFC 8536 3.2: time type 0 covers instants before the first transition.
            if (t < transitions[0].ts) return tz.timetypes[0].offset;
            if (t >= transitions[transitions.len - 1].ts) {
                if (self.rule) |rule| return rule.offset(t);
            }
            // Last transition at or before t.
            var lo: usize = 0;
            var hi: usize = transitions.len;
            while (hi - lo > 1) {
                const mid = lo + (hi - lo) / 2;
                if (transitions[mid].ts <= t) lo = mid else hi = mid;
            }
            assert(lo < transitions.len);
            assert(transitions[lo].ts <= t);
            return transitions[lo].timetype.offset;
        }
        if (self.rule) |rule| return rule.offset(t);
        return 0;
    }
};

/// Load the local zone the way libc and the JVM pick it: TZ when set, else /etc/localtime.
/// `tz_env` is the raw TZ value, or null when TZ is unset.
pub fn load(
    io: std.Io,
    arena: std.mem.Allocator,
    tz_env: ?[]const u8,
) error{OutOfMemory}!Zone {
    if (comptime builtin.target.os.tag == .windows) return .{ .windows = true };
    const is_free = builtin.target.os.tag == .freestanding or builtin.target.os.tag == .wasi;
    if (comptime is_free) return .utc;
    const value = tz_env orelse return try load_file(io, arena, "/etc/localtime") orelse .utc;
    // An empty TZ means UTC, as in glibc and musl.
    if (value.len == 0 or value.len > tz_env_len_max) return .utc;
    assert(value.len <= tz_env_len_max);
    const name = if (value[0] == ':') value[1..] else value;
    if (name.len == 0) return .utc;
    assert(name.len > 0);
    assert(name.len <= value.len);
    if (name[0] == '/') return try load_file(io, arena, name) orelse .utc;
    if (std.mem.indexOf(u8, name, "..") == null) {
        const path = try std.fmt.allocPrint(arena, "{s}{s}", .{ zoneinfo_dir, name });
        if (try load_file(io, arena, path)) |zone| return zone;
    }
    if (value[0] != ':') {
        if (parse_rule(value)) |rule| return .{ .rule = rule };
    }
    return .utc;
}

/// The zone in the TZif file at `path`; null when it is absent or unusable, but running out
/// of memory is an error.
fn load_file(io: std.Io, arena: std.mem.Allocator, path: []const u8) error{OutOfMemory}!?Zone {
    assert(path.len > 0);
    assert(path.len <= tz_env_len_max + zoneinfo_dir.len);
    const limit: std.Io.Limit = .limited(tzif_size_max);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, arena, limit) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    assert(bytes.len <= tzif_size_max);
    var reader: std.Io.Reader = .fixed(bytes);
    const tz = std.tz.Tz.parse(arena, &reader) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    for (tz.timetypes) |tt| {
        if (@abs(tt.offset) > offset_abs_max) return null;
    }
    for (tz.transitions) |tr| {
        if (@abs(tr.timetype.offset) > offset_abs_max) return null;
    }
    const rule: ?Rule = if (tz.footer) |footer| parse_rule(footer) else null;
    return .{ .tzif = tz, .rule = rule };
}

// ---- POSIX TZ rules ----

/// A POSIX TZ string such as "CET-1CEST,M3.5.0,M10.5.0/3". Offsets are seconds east of UTC
/// (the string itself counts west, so the signs flip on parse).
pub const Rule = struct {
    std_offset: i32,
    dst: ?Dst = null,

    const Dst = struct {
        offset: i32,
        start: Date,
        start_time: i32,
        end: Date,
        end_time: i32,
    };

    const Date = union(enum) {
        /// Jn: 1..365, February 29 is never counted.
        julian_no_leap: u16,
        /// n: 0..365, February 29 is counted in leap years.
        julian_zero: u16,
        /// Mm.w.d: day d (0 = Sunday) of week w (5 = last) of month m.
        month_week_day: struct { month: u8, week: u8, day: u8 },
    };

    pub fn offset(self: Rule, t: i64) i32 {
        assert(@abs(self.std_offset) <= offset_abs_max);
        const dst = self.dst orelse return self.std_offset;
        assert(@abs(dst.offset) <= offset_abs_max);
        const year = year_of_days(@divFloor(t + self.std_offset, 86400));
        const start = day_of_year_date(year, dst.start) * 86400 + dst.start_time - self.std_offset;
        const end = day_of_year_date(year, dst.end) * 86400 + dst.end_time - dst.offset;
        const in_dst = if (start < end)
            start <= t and t < end
        else
            !(end <= t and t < start);
        return if (in_dst) dst.offset else self.std_offset;
    }
};

pub fn parse_rule(text: []const u8) ?Rule {
    if (text.len > tz_env_len_max) return null;
    var p: RuleParser = .{ .s = text };
    if (!p.name()) return null;
    const std_west = p.posix_offset() orelse return null;
    if (@abs(std_west) > offset_abs_max) return null;
    var rule: Rule = .{ .std_offset = -std_west };
    if (p.done()) return rule;
    if (!p.name()) return null;
    var dst_west = std_west - 3600;
    if (!p.done() and p.peek() != ',') dst_west = p.posix_offset() orelse return null;
    if (@abs(dst_west) > offset_abs_max) return null;
    // tzcode's default when a DST name has no rule: the current US rule.
    var start: Rule.Date = .{ .month_week_day = .{ .month = 3, .week = 2, .day = 0 } };
    var end: Rule.Date = .{ .month_week_day = .{ .month = 11, .week = 1, .day = 0 } };
    var start_time: i32 = 7200;
    var end_time: i32 = 7200;
    if (!p.done()) {
        if (!p.eat(',')) return null;
        start = p.date() orelse return null;
        if (p.eat('/')) start_time = p.posix_offset() orelse return null;
        if (!p.eat(',')) return null;
        end = p.date() orelse return null;
        if (p.eat('/')) end_time = p.posix_offset() orelse return null;
        if (!p.done()) return null;
    }
    assert(p.done());
    assert(@abs(rule.std_offset) <= offset_abs_max);
    rule.dst = .{
        .offset = -dst_west,
        .start = start,
        .start_time = start_time,
        .end = end,
        .end_time = end_time,
    };
    return rule;
}

const RuleParser = struct {
    s: []const u8,
    i: usize = 0,

    fn done(p: *const RuleParser) bool {
        assert(p.i <= p.s.len);
        assert(p.s.len <= tz_env_len_max);
        return p.i == p.s.len;
    }

    fn peek(p: *const RuleParser) u8 {
        assert(p.s.len > 0);
        assert(p.i < p.s.len);
        return p.s[p.i];
    }

    fn eat(p: *RuleParser, c: u8) bool {
        assert(c != 0);
        if (p.done() or p.s[p.i] != c) return false;
        p.i += 1;
        assert(p.i <= p.s.len);
        return true;
    }

    /// Zone abbreviation: three or more letters, or anything but '>' inside <...>.
    fn name(p: *RuleParser) bool {
        assert(p.i <= p.s.len);
        defer assert(p.i <= p.s.len);
        if (p.eat('<')) {
            const begin = p.i;
            while (!p.done() and p.peek() != '>') p.i += 1;
            if (p.i - begin < 3) return false;
            return p.eat('>');
        }
        const begin = p.i;
        while (!p.done() and std.ascii.isAlphabetic(p.peek())) p.i += 1;
        return p.i - begin >= 3;
    }

    fn number(p: *RuleParser, max: u32) ?u32 {
        assert(max > 0);
        assert(max < 1000);
        const begin = p.i;
        var n: u32 = 0;
        while (!p.done() and std.ascii.isDigit(p.peek())) {
            n = n * 10 + (p.peek() - '0');
            if (n > max) return null;
            p.i += 1;
        }
        if (p.i == begin) return null;
        assert(n <= max);
        return n;
    }

    /// [+-]hh[:mm[:ss]], in seconds. RFC 8536 allows hours up to 167 in rule times.
    fn posix_offset(p: *RuleParser) ?i32 {
        var sign: i32 = 1;
        if (p.eat('-')) sign = -1 else _ = p.eat('+');
        const hours = p.number(167) orelse return null;
        var seconds: i32 = @intCast(hours * 3600);
        if (p.eat(':')) {
            seconds += @intCast((p.number(59) orelse return null) * 60);
            if (p.eat(':')) seconds += @intCast(p.number(59) orelse return null);
        }
        assert(seconds >= 0);
        assert(seconds < 168 * 3600);
        return sign * seconds;
    }

    fn date(p: *RuleParser) ?Rule.Date {
        assert(p.i <= p.s.len);
        assert(p.s.len > 0);
        if (p.eat('J')) {
            const n = p.number(365) orelse return null;
            if (n == 0) return null;
            return .{ .julian_no_leap = @intCast(n) };
        }
        if (p.eat('M')) {
            const month = p.number(12) orelse return null;
            if (month == 0 or !p.eat('.')) return null;
            const week = p.number(5) orelse return null;
            if (week == 0 or !p.eat('.')) return null;
            const day = p.number(6) orelse return null;
            return .{ .month_week_day = .{
                .month = @intCast(month),
                .week = @intCast(week),
                .day = @intCast(day),
            } };
        }
        const n = p.number(365) orelse return null;
        return .{ .julian_zero = @intCast(n) };
    }
};

// ---- calendar ----

fn is_leap(year: i64) bool {
    assert(year > -(1 << 40));
    assert(year < 1 << 40);
    return @mod(year, 4) == 0 and (@mod(year, 100) != 0 or @mod(year, 400) == 0);
}

fn month_length(year: i64, month: u8) u8 {
    assert(month >= 1);
    assert(month <= 12);
    const lengths = [12]u8{ 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
    if (month == 2 and is_leap(year)) return 29;
    assert(lengths[month - 1] >= 28);
    return lengths[month - 1];
}

/// Days since 1970-01-01 (Howard Hinnant's days_from_civil).
fn days_from_civil(year: i64, month: u8, day: u8) i64 {
    assert(month >= 1);
    assert(month <= 12);
    assert(day >= 1);
    assert(day <= 31);
    const y = if (month <= 2) year - 1 else year;
    const era = @divFloor(y, 400);
    const yoe = y - era * 400;
    const m: i64 = month;
    const doy = @divFloor(153 * (if (m > 2) m - 3 else m + 9) + 2, 5) + day - 1;
    const doe = yoe * 365 + @divFloor(yoe, 4) - @divFloor(yoe, 100) + doy;
    assert(doe >= 0);
    assert(doe < 146097);
    return era * 146097 + doe - 719468;
}

fn year_of_days(days: i64) i64 {
    const z = days + 719468;
    const era = @divFloor(z, 146097);
    const doe = z - era * 146097;
    assert(doe >= 0);
    assert(doe < 146097);
    const leap_days = @divFloor(doe, 1460) - @divFloor(doe, 36524) + @divFloor(doe, 146096);
    const yoe = @divFloor(doe - leap_days, 365);
    const doy = doe - (365 * yoe + @divFloor(yoe, 4) - @divFloor(yoe, 100));
    assert(doy >= 0);
    assert(doy < 366);
    const mp = @divFloor(5 * doy + 2, 153);
    const y = yoe + era * 400;
    return if (mp >= 10) y + 1 else y;
}

/// Days since 1970-01-01 of the rule date in `year`.
fn day_of_year_date(year: i64, date: Rule.Date) i64 {
    const jan1 = days_from_civil(year, 1, 1);
    assert(year_of_days(jan1) == year);
    switch (date) {
        .julian_no_leap => |n| {
            assert(n >= 1);
            assert(n <= 365);
            const leap_shift: i64 = if (is_leap(year) and n >= 60) 1 else 0;
            return jan1 + n - 1 + leap_shift;
        },
        .julian_zero => |n| {
            assert(n <= 365);
            return jan1 + n;
        },
        .month_week_day => |mwd| {
            const first = days_from_civil(year, mwd.month, 1);
            const first_weekday = @mod(first + 4, 7); // 1970-01-01 was a Thursday.
            const first_match = 1 + @mod(@as(i64, mwd.day) - first_weekday, 7);
            var day: i64 = first_match + (@as(i64, mwd.week) - 1) * 7;
            while (day > month_length(year, mwd.month)) day -= 7;
            assert(day >= 1);
            assert(day <= 31);
            assert(@mod(first + day - 1 + 4, 7) == mwd.day);
            return first + day - 1;
        },
    }
}

fn windows_offset() i32 {
    if (comptime builtin.target.os.tag != .windows) unreachable;
    const SystemTime = extern struct {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        milliseconds: u16,
    };
    const TimeZoneInformation = extern struct {
        bias: i32,
        standard_name: [32]u16,
        standard_date: SystemTime,
        standard_bias: i32,
        daylight_name: [32]u16,
        daylight_date: SystemTime,
        daylight_bias: i32,
    };
    const kernel32 = struct {
        extern "kernel32" fn GetTimeZoneInformation(
            info: *TimeZoneInformation,
        ) callconv(.winapi) u32;
    };
    var info: TimeZoneInformation = undefined;
    const id = kernel32.GetTimeZoneInformation(&info);
    // UTC = local + bias, in minutes.
    const bias: i32 = switch (id) {
        1 => info.bias + info.standard_bias,
        2 => info.bias + info.daylight_bias,
        0 => info.bias,
        else => return 0,
    };
    if (@abs(bias) > offset_abs_max / 60) return 0;
    assert(@abs(bias) <= offset_abs_max / 60);
    assert(@sizeOf(TimeZoneInformation) == 172);
    return -bias * 60;
}

// ---- tests ----

const testing = std.testing;

test "calendar helpers match known dates" {
    try testing.expectEqual(@as(i64, 0), days_from_civil(1970, 1, 1));
    try testing.expectEqual(@as(i64, 20429), days_from_civil(2025, 12, 7));
    try testing.expectEqual(@as(i64, 2025), year_of_days(20429));
    try testing.expectEqual(@as(i64, 1969), year_of_days(-1));
    try testing.expectEqual(@as(i64, 2024), year_of_days(days_from_civil(2024, 12, 31)));
    try testing.expectEqual(@as(i64, 2025), year_of_days(days_from_civil(2025, 1, 1)));
}

test "POSIX rule: central Europe" {
    const rule = parse_rule("CET-1CEST,M3.5.0,M10.5.0/3").?;
    try testing.expectEqual(@as(i32, 3600), rule.std_offset);
    try testing.expectEqual(@as(i32, 7200), rule.dst.?.offset);
    // 2026-03-29 01:00 UTC is the switch to CEST; 2026-10-25 01:00 UTC is the switch back.
    const spring = days_from_civil(2026, 3, 29) * 86400 + 3600;
    const autumn = days_from_civil(2026, 10, 25) * 86400 + 3600;
    try testing.expectEqual(@as(i32, 3600), rule.offset(spring - 1));
    try testing.expectEqual(@as(i32, 7200), rule.offset(spring));
    try testing.expectEqual(@as(i32, 7200), rule.offset(autumn - 1));
    try testing.expectEqual(@as(i32, 3600), rule.offset(autumn));
    try testing.expectEqual(@as(i32, 3600), rule.offset(days_from_civil(2026, 12, 7) * 86400));
}

test "POSIX rule: US eastern, southern hemisphere, fixed and quoted names" {
    const ny = parse_rule("EST5EDT,M3.2.0,M11.1.0").?;
    // 2026-03-08 07:00 UTC (02:00 EST) starts EDT.
    const ny_start = days_from_civil(2026, 3, 8) * 86400 + 7 * 3600;
    try testing.expectEqual(@as(i32, -5 * 3600), ny.offset(ny_start - 1));
    try testing.expectEqual(@as(i32, -4 * 3600), ny.offset(ny_start));
    // No rule after the DST name means the US default.
    const ny_default = parse_rule("EST5EDT").?;
    try testing.expectEqual(@as(i32, -4 * 3600), ny_default.offset(ny_start));

    const sydney = parse_rule("AEST-10AEDT,M10.1.0,M4.1.0/3").?;
    const january = days_from_civil(2026, 1, 15) * 86400;
    const june = days_from_civil(2026, 6, 15) * 86400;
    try testing.expectEqual(@as(i32, 11 * 3600), sydney.offset(january));
    try testing.expectEqual(@as(i32, 10 * 3600), sydney.offset(june));

    const kolkata = parse_rule("IST-5:30").?;
    try testing.expectEqual(@as(i32, 5 * 3600 + 1800), kolkata.offset(0));
    const quoted = parse_rule("<+0330>-3:30").?;
    try testing.expectEqual(@as(i32, 3 * 3600 + 1800), quoted.offset(0));
    const utc0 = parse_rule("UTC0").?;
    try testing.expectEqual(@as(i32, 0), utc0.offset(0));
    // Rule times may run past 24 hours, zone offsets may not.
    try testing.expect(parse_rule("FOO-100") == null);
    try testing.expect(parse_rule("EST5EDT-30,M3.2.0,M11.1.0") == null);
    try testing.expect(parse_rule("EST5EDT,M3.2.0/-1,M11.1.0/100") != null);
}

test "POSIX rule: malformed strings are rejected" {
    try testing.expect(parse_rule("") == null);
    try testing.expect(parse_rule("UTC") == null);
    try testing.expect(parse_rule("Europe/Zagreb") == null);
    try testing.expect(parse_rule("CET-1CEST,M3.5.0") == null);
    try testing.expect(parse_rule("CET-1CEST,M13.5.0,M10.5.0") == null);
    try testing.expect(parse_rule("CET-1CEST,M3.5.0,M10.5.0/3junk") == null);
}

test "Zone: UTC and fixed rule" {
    try testing.expectEqual(@as(i32, 0), Zone.utc.offset(1_800_000_000));
    const zone: Zone = .{ .rule = parse_rule("IST-5:30").? };
    try testing.expectEqual(@as(i32, 19800), zone.offset(1_800_000_000));
}

test "Zone: system zoneinfo agrees with its own POSIX footer" {
    if (comptime builtin.target.os.tag == .windows) return error.SkipZigTest;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const zone = try load(testing.io, arena, "Europe/Zagreb");
    const tz = zone.tzif orelse return error.SkipZigTest; // No zoneinfo on this machine.
    try testing.expect(tz.transitions.len > 0);
    // 2026-07-01 is CEST, 2026-12-07 is CET, through the TZif table or the footer rule.
    try testing.expectEqual(@as(i32, 7200), zone.offset(days_from_civil(2026, 7, 1) * 86400));
    try testing.expectEqual(@as(i32, 3600), zone.offset(days_from_civil(2026, 12, 7) * 86400));
    // Far past any table, the footer decides.
    try testing.expectEqual(@as(i32, 7200), zone.offset(days_from_civil(2100, 7, 1) * 86400));
    // Before 1970 Zagreb was not on CET rules yet in every year, but 1900 is well defined.
    _ = zone.offset(days_from_civil(1900, 1, 1) * 86400);
    const empty = try load(testing.io, arena, "");
    try testing.expectEqual(@as(i32, 0), empty.offset(0));
    const posix = try load(testing.io, arena, "IST-5:30");
    try testing.expectEqual(@as(i32, 19800), posix.offset(0));
}
