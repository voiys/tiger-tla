//! TLC trace text parser for `--auto-symmetry` replay (see `auto_symmetry.zig`).

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none = value.none;

const cand_mod = @import("auto_symmetry_cand.zig");
const OomError = cand_mod.OomError;
const WalkStatus = cand_mod.WalkStatus;
const collect_model_vals_in = cand_mod.collect_model_vals_in;
const collect_env_override_vals = cand_mod.collect_env_override_vals;

const max_parse_depth: usize = 64;
const max_parse_steps: u32 = 1 << 20;
const max_replay_states: usize = 16384;

pub const ParsedTrace = struct {
    rows: std.ArrayList(ValueId) = .empty,
    state_count: u32 = 0,
    var_count: u32 = 0,

    pub fn deinit(self: *ParsedTrace, gpa: Allocator) void {
        assert(self.rows.items.len == @as(usize, self.state_count) * self.var_count);
        assert(self.state_count <= max_replay_states);
        self.rows.deinit(gpa);
        self.* = .{};
    }

    pub fn row(self: *const ParsedTrace, idx: u32) []const ValueId {
        assert(idx < self.state_count);
        assert(self.var_count > 0);
        const n: usize = self.var_count;
        return self.rows.items[@as(usize, idx) * n ..][0..n];
    }
};

fn collect_all_model_names(
    gpa: Allocator,
    env: *const ModelEnv,
    out: *std.AutoHashMapUnmanaged(StrId, void),
) OomError!WalkStatus {
    assert(env.frozen);
    assert(out.count() == 0);
    var cit = env.const_vals.iterator();
    while (cit.next()) |e| {
        if (e.value_ptr.val != none) {
            if ((try collect_model_vals_in(gpa, &env.pool, e.value_ptr.val, out)) != .complete) {
                return .budget_exceeded;
            }
        }
    }
    if ((try collect_env_override_vals(gpa, env, out)) != .complete) {
        return .budget_exceeded;
    }
    for (env.cfg.constants.items) |c| {
        if (c.kind == .model_val and c.str_val != invalid) try out.put(gpa, c.str_val, {});
    }
    return .complete;
}

/// Parses a TLC-formatted `trace_text` (including `--diff-trace` and `(unchanged)`) into
/// promoted `ValueId` state rows. Returns `null` if any value cannot be parsed cleanly.
pub fn parse_trace_states(
    gpa: Allocator,
    env: *ModelEnv,
    trace_text: []const u8,
) OomError!?ParsedTrace {
    assert(env.frozen);
    const n = env.var_count();
    if (n == 0 or trace_text.len == 0) return null;
    var model_names: std.AutoHashMapUnmanaged(StrId, void) = .empty;
    defer model_names.deinit(gpa);
    if ((try collect_all_model_names(gpa, env, &model_names)) != .complete) return null;
    var out: ParsedTrace = .{ .var_count = n };
    errdefer out.deinit(gpa);
    var pos: usize = 0;
    while (pos < trace_text.len) {
        while (pos < trace_text.len and
            (trace_text[pos] == '\n' or trace_text[pos] == '\r'))
        {
            pos += 1;
        }
        if (pos >= trace_text.len) break;
        if (!std.mem.startsWith(u8, trace_text[pos..], "State ")) return null;
        const nl = std.mem.indexOfScalarPos(u8, trace_text, pos, '\n') orelse trace_text.len;
        const body_start = if (nl < trace_text.len) nl + 1 else trace_text.len;
        const next_state = find_next_state_header(trace_text, body_start);
        if (out.state_count >= max_replay_states) return null;
        const ok = try parse_one_state(
            gpa,
            env,
            &model_names,
            trace_text[body_start..next_state],
            &out,
        );
        if (!ok) {
            out.deinit(gpa);
            return null;
        }
        pos = next_state;
    }
    if (out.state_count == 0) {
        out.deinit(gpa);
        return null;
    }
    assert(out.rows.items.len == @as(usize, out.state_count) * n);
    return out;
}

fn find_next_state_header(text: []const u8, start: usize) usize {
    assert(start <= text.len);
    var p = start;
    while (p < text.len) {
        if ((p == start or text[p - 1] == '\n') and
            std.mem.startsWith(u8, text[p..], "State "))
        {
            return p;
        }
        p = if (std.mem.indexOfScalarPos(u8, text, p, '\n')) |nl| nl + 1 else text.len;
    }
    assert(p == text.len);
    return text.len;
}

fn parse_one_state(
    gpa: Allocator,
    env: *ModelEnv,
    model_names: *const std.AutoHashMapUnmanaged(StrId, void),
    body: []const u8,
    out: *ParsedTrace,
) OomError!bool {
    assert(out.var_count == env.var_count());
    const n: usize = out.var_count;
    const base = out.rows.items.len;
    try out.rows.resize(gpa, base + n);
    var committed = false;
    defer if (!committed) out.rows.shrinkRetainingCapacity(base);
    const slot = out.rows.items[base .. base + n];
    if (out.state_count > 0) {
        @memcpy(slot, out.rows.items[base - n .. base]);
    } else {
        @memset(slot, none);
    }
    const trimmed = std.mem.trim(u8, body, " \t\r\n");
    if (std.mem.eql(u8, trimmed, "(unchanged)")) {
        if (out.state_count == 0) return false;
        out.state_count += 1;
        committed = true;
        return true;
    }
    var p: usize = 0;
    while (p < trimmed.len) {
        while (p < trimmed.len and std.ascii.isWhitespace(trimmed[p])) p += 1;
        if (p >= trimmed.len) break;
        if (std.mem.startsWith(u8, trimmed[p..], "/\\")) {
            p += 2;
            while (p < trimmed.len and
                (trimmed[p] == ' ' or trimmed[p] == '\t')) p += 1;
        }
        const name_start = p;
        while (p < trimmed.len and is_ident_char(trimmed[p])) p += 1;
        if (p == name_start) return false;
        const vname = trimmed[name_start..p];
        const sid = env.strings.lookup(vname) orelse return false;
        const vidx = env.var_index.get(sid) orelse return false;
        while (p < trimmed.len and
            (trimmed[p] == ' ' or trimmed[p] == '\t')) p += 1;
        if (p >= trimmed.len or trimmed[p] != '=') return false;
        p += 1;
        var vp: ValueParser = .{
            .gpa = gpa,
            .env = env,
            .model_names = model_names,
            .src = trimmed,
            .pos = p,
        };
        defer vp.deinit();
        const val = (try vp.parse_value()) orelse return false;
        const prom = env.pool.promote(val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        slot[vidx] = prom;
        p = vp.pos;
        env.reset_scratch();
    }
    for (slot) |v| if (v == none) return false;
    out.state_count += 1;
    committed = true;
    assert(out.rows.items.len == @as(usize, out.state_count) * n);
    return true;
}

fn is_ident_char(c: u8) bool {
    const ok = std.ascii.isAlphanumeric(c) or c == '_';
    assert(ok == (std.ascii.isAlphabetic(c) or std.ascii.isDigit(c) or c == '_'));
    return ok;
}

const ContainerKind = enum(u8) { tuple, set_enum, record, fcn };

const ParseFrame = struct {
    kind: ContainerKind,
    val_base: u32,
    key_base: u32,
    field_base: u32,
    expect_val: bool = false,
};

const ValueParser = struct {
    gpa: Allocator,
    env: *ModelEnv,
    model_names: *const std.AutoHashMapUnmanaged(StrId, void),
    src: []const u8,
    pos: usize,
    frames: [max_parse_depth]ParseFrame = undefined,
    fsp: usize = 0,
    vals: std.ArrayList(ValueId) = .empty,
    keys: std.ArrayList(ValueId) = .empty,
    fields: std.ArrayList(StrId) = .empty,
    str_buf: std.ArrayList(u8) = .empty,

    fn deinit(self: *ValueParser) void {
        assert(self.fsp <= max_parse_depth);
        assert(self.pos <= self.src.len);
        self.vals.deinit(self.gpa);
        self.keys.deinit(self.gpa);
        self.fields.deinit(self.gpa);
        self.str_buf.deinit(self.gpa);
    }

    fn skip_ws(self: *ValueParser) void {
        assert(self.pos <= self.src.len);
        while (self.pos < self.src.len and std.ascii.isWhitespace(self.src[self.pos])) {
            self.pos += 1;
        }
        assert(self.pos <= self.src.len);
    }

    fn parse_value(self: *ValueParser) OomError!?ValueId {
        assert(self.fsp == 0);
        assert(self.vals.items.len == 0);
        var steps: u32 = 0;
        var need_expr = true;
        while (steps < max_parse_steps) : (steps += 1) {
            self.skip_ws();
            if (need_expr) {
                const opened = (try self.parse_expr_start()) orelse return null;
                need_expr = opened;
                continue;
            }
            if (self.fsp == 0) {
                if (self.vals.items.len != 1) return null;
                return self.vals.pop().?;
            }
            const cont = (try self.advance_container()) orelse return null;
            need_expr = cont;
        }
        return null;
    }

    fn parse_expr_start(self: *ValueParser) OomError!?bool {
        assert(self.pos <= self.src.len);
        assert(self.fsp <= max_parse_depth);
        if (self.pos >= self.src.len) return null;
        if (self.starts_with("<<")) return self.open_seq();
        if (self.src[self.pos] == '{') return self.open_set();
        if (self.src[self.pos] == '[') return self.open_record();
        if (self.src[self.pos] == '(') return self.open_fcn();
        if (self.src[self.pos] == '"') {
            const v = (try self.parse_string_val()) orelse return null;
            try self.vals.append(self.gpa, v);
            return false;
        }
        if (self.src[self.pos] == '-' or std.ascii.isDigit(self.src[self.pos])) {
            const v = (try self.parse_int_or_interval()) orelse return null;
            try self.vals.append(self.gpa, v);
            return false;
        }
        if (is_ident_char(self.src[self.pos])) {
            const v = (try self.parse_ident_val()) orelse return null;
            try self.vals.append(self.gpa, v);
            return false;
        }
        return null;
    }

    fn starts_with(self: *const ValueParser, lit: []const u8) bool {
        assert(lit.len > 0);
        assert(self.pos <= self.src.len);
        return std.mem.startsWith(u8, self.src[self.pos..], lit);
    }

    fn open_seq(self: *ValueParser) OomError!?bool {
        assert(self.starts_with("<<"));
        self.pos += 2;
        self.skip_ws();
        if (self.starts_with(">>")) {
            self.pos += 2;
            const empty_t = self.env.pool.mk_tuple(&.{}) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
            try self.vals.append(self.gpa, empty_t);
            return false;
        }
        return self.push_frame(.tuple);
    }

    fn open_set(self: *ValueParser) OomError!?bool {
        assert(self.src[self.pos] == '{');
        self.pos += 1;
        self.skip_ws();
        if (self.pos < self.src.len and self.src[self.pos] == '}') {
            self.pos += 1;
            const empty_s = self.env.pool.mk_set_raw(&.{}) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
            try self.vals.append(self.gpa, empty_s);
            return false;
        }
        return self.push_frame(.set_enum);
    }

    fn open_record(self: *ValueParser) OomError!?bool {
        assert(self.src[self.pos] == '[');
        self.pos += 1;
        if ((try self.push_frame(.record)) == null) return null;
        return self.read_record_field();
    }

    fn open_fcn(self: *ValueParser) OomError!?bool {
        assert(self.src[self.pos] == '(');
        self.pos += 1;
        return self.push_frame(.fcn);
    }

    fn push_frame(self: *ValueParser, kind: ContainerKind) OomError!?bool {
        assert(self.pos <= self.src.len);
        if (self.fsp >= max_parse_depth) return null;
        self.frames[self.fsp] = .{
            .kind = kind,
            .val_base = @intCast(self.vals.items.len),
            .key_base = @intCast(self.keys.items.len),
            .field_base = @intCast(self.fields.items.len),
        };
        self.fsp += 1;
        assert(self.fsp <= max_parse_depth);
        return true;
    }

    fn read_record_field(self: *ValueParser) OomError!?bool {
        assert(self.fsp > 0);
        assert(self.frames[self.fsp - 1].kind == .record);
        self.skip_ws();
        if (self.pos >= self.src.len) return null;
        const sid: StrId = if (self.src[self.pos] == '"') blk: {
            if (!try self.read_escaped_string()) return null;
            break :blk (try self.intern_or_lookup(self.str_buf.items)) orelse return null;
        } else blk: {
            const st = self.pos;
            while (self.pos < self.src.len and is_ident_char(self.src[self.pos])) self.pos += 1;
            if (self.pos == st) return null;
            break :blk (try self.intern_or_lookup(self.src[st..self.pos])) orelse return null;
        };
        self.skip_ws();
        if (!self.starts_with("|->")) return null;
        self.pos += 3;
        try self.fields.append(self.gpa, sid);
        return true;
    }

    fn intern_or_lookup(self: *ValueParser, text: []const u8) OomError!?StrId {
        assert(text.len <= std.math.maxInt(u32));
        assert(self.env.frozen);
        if (self.env.strings.lookup(text)) |s| return s;
        if (self.env.strings.read_only) return null;
        return try self.env.strings.intern(self.gpa, text);
    }

    fn finish_frame(self: *ValueParser, val_base: usize, val: ValueId) OomError!bool {
        assert(self.fsp > 0);
        assert(val_base <= self.vals.items.len);
        self.vals.shrinkRetainingCapacity(val_base);
        self.fsp -= 1;
        try self.vals.append(self.gpa, val);
        return false;
    }

    fn advance_container(self: *ValueParser) OomError!?bool {
        assert(self.fsp > 0);
        const top = &self.frames[self.fsp - 1];
        switch (top.kind) {
            .tuple => {
                if (self.pos < self.src.len and self.src[self.pos] == ',') {
                    self.pos += 1;
                    return true;
                }
                if (!self.starts_with(">>")) return null;
                self.pos += 2;
                const items = self.vals.items[top.val_base..];
                const tv = self.env.pool.mk_tuple(items) catch |e| return oom_or_null(bool, e);
                return try self.finish_frame(top.val_base, tv);
            },
            .set_enum => {
                if (self.pos < self.src.len and self.src[self.pos] == ',') {
                    self.pos += 1;
                    return true;
                }
                if (self.pos >= self.src.len or self.src[self.pos] != '}') return null;
                self.pos += 1;
                const items = self.vals.items[top.val_base..];
                const sv = self.env.pool.mk_set_raw(items) catch |e| return oom_or_null(bool, e);
                return try self.finish_frame(top.val_base, sv);
            },
            .record => return self.advance_record(),
            .fcn => return self.advance_fcn(),
        }
    }

    fn advance_record(self: *ValueParser) OomError!?bool {
        assert(self.fsp > 0);
        assert(self.frames[self.fsp - 1].kind == .record);
        const top = self.frames[self.fsp - 1];
        if (self.pos < self.src.len and self.src[self.pos] == ',') {
            self.pos += 1;
            return self.read_record_field();
        }
        if (self.pos >= self.src.len or self.src[self.pos] != ']') return null;
        self.pos += 1;
        const names = self.fields.items[top.field_base..];
        const vals = self.vals.items[top.val_base..];
        if (names.len != vals.len) return null;
        const rv = self.env.pool.mk_record(names, vals) catch |e| return oom_or_null(bool, e);
        self.fields.shrinkRetainingCapacity(top.field_base);
        return try self.finish_frame(top.val_base, rv);
    }

    fn advance_fcn(self: *ValueParser) OomError!?bool {
        assert(self.fsp > 0);
        assert(self.frames[self.fsp - 1].kind == .fcn);
        const top = &self.frames[self.fsp - 1];
        if (!top.expect_val) {
            if (!self.starts_with(":>")) return null;
            self.pos += 2;
            const k = self.vals.pop() orelse return null;
            try self.keys.append(self.gpa, k);
            top.expect_val = true;
            return true;
        }
        if (self.starts_with("@@")) {
            self.pos += 2;
            top.expect_val = false;
            return true;
        }
        if (self.pos >= self.src.len or self.src[self.pos] != ')') return null;
        self.pos += 1;
        const ks = self.keys.items[top.key_base..];
        const vs = self.vals.items[top.val_base..];
        if (ks.len != vs.len) return null;
        const fv = self.env.pool.mk_fcn_pairs(ks, vs) catch |e| return oom_or_null(bool, e);
        self.keys.shrinkRetainingCapacity(top.key_base);
        return try self.finish_frame(top.val_base, fv);
    }

    fn read_escaped_string(self: *ValueParser) OomError!bool {
        assert(self.pos < self.src.len);
        assert(self.src[self.pos] == '"');
        self.pos += 1;
        self.str_buf.clearRetainingCapacity();
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            self.pos += 1;
            if (c == '"') return true;
            if (c != '\\') {
                try self.str_buf.append(self.gpa, c);
                continue;
            }
            if (self.pos >= self.src.len) return false;
            const esc = self.src[self.pos];
            self.pos += 1;
            const out_c: u8 = switch (esc) {
                '\\' => '\\',
                '"' => '"',
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                'f' => 0x0c,
                else => esc,
            };
            try self.str_buf.append(self.gpa, out_c);
        }
        assert(self.pos == self.src.len);
        return false;
    }

    fn parse_string_val(self: *ValueParser) OomError!?ValueId {
        assert(self.src[self.pos] == '"');
        if (!try self.read_escaped_string()) return null;
        const v = self.env.pool.mk_str_text(self.str_buf.items) catch |e|
            return oom_or_null(ValueId, e);
        assert(v != none);
        return v;
    }

    fn parse_int_or_interval(self: *ValueParser) OomError!?ValueId {
        assert(self.pos < self.src.len);
        const lo = self.read_i64() orelse return null;
        if (self.starts_with("..")) {
            self.pos += 2;
            const hi = self.read_i64() orelse return null;
            return self.env.pool.mk_interval(lo, hi) catch |e| return oom_or_null(ValueId, e);
        }
        const v = self.env.pool.mk_int(lo) catch |e| return oom_or_null(ValueId, e);
        assert(v != none);
        return v;
    }

    fn read_i64(self: *ValueParser) ?i64 {
        assert(self.pos <= self.src.len);
        const st = self.pos;
        if (self.pos < self.src.len and self.src[self.pos] == '-') self.pos += 1;
        const dig_start = self.pos;
        while (self.pos < self.src.len and std.ascii.isDigit(self.src[self.pos])) self.pos += 1;
        if (self.pos == dig_start) return null;
        assert(self.pos > st);
        return std.fmt.parseInt(i64, self.src[st..self.pos], 10) catch null;
    }

    fn parse_ident_val(self: *ValueParser) OomError!?ValueId {
        assert(self.pos < self.src.len);
        const st = self.pos;
        while (self.pos < self.src.len and is_ident_char(self.src[self.pos])) self.pos += 1;
        assert(self.pos > st);
        const tok = self.src[st..self.pos];
        if (std.mem.eql(u8, tok, "TRUE")) return self.env.pool.mk_bool(true);
        if (std.mem.eql(u8, tok, "FALSE")) return self.env.pool.mk_bool(false);
        if (std.mem.eql(u8, tok, "Nat")) {
            return self.env.pool.mk_inf(.inf_nat) catch |e| return oom_or_null(ValueId, e);
        }
        if (std.mem.eql(u8, tok, "Int")) {
            return self.env.pool.mk_inf(.inf_int) catch |e| return oom_or_null(ValueId, e);
        }
        if (std.mem.eql(u8, tok, "STRING")) {
            return self.env.pool.mk_inf(.inf_string) catch |e| return oom_or_null(ValueId, e);
        }
        const sid = self.env.strings.lookup(tok) orelse return null;
        if (!self.model_names.contains(sid)) return null;
        return self.env.pool.mk_model(sid) catch |e| return oom_or_null(ValueId, e);
    }
};

fn oom_or_null(T: type, err: value.Error) OomError!?T {
    assert(err == error.OutOfMemory or err == error.EvalFailed);
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.EvalFailed => null,
    };
}
