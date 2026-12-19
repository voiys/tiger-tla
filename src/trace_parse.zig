//! NDJSON line parse policy and parse-failure diagnostics.

const std = @import("std");
const assert = std.debug.assert;
const json_doc = @import("json_doc.zig");
const json_parse = @import("json_parse.zig");

const json_depth_max: u32 = 128;
const json_nodes_max: u32 = 1 << 22;

/// The parse policy of a trace line: whole-number floats up to 2^53 become integers, integers
/// beyond i64 are inexact numbers, and `line` is the 1-based line of the span's first byte.
pub fn parse_opts(line: u32) json_parse.ParseOpts {
    assert(line >= 1);
    return .{
        .float_ints = .exact,
        .int_overflow = .num,
        .max_depth = json_depth_max,
        .max_nodes = json_nodes_max,
        .start_line = line,
    };
}

fn escape_message(err: json_doc.EscapeError) []const u8 {
    const msg_pair = "invalid UTF-16 surrogate pair in JSON string";
    assert(err != error.OutOfMemory);
    return switch (err) {
        error.OutOfMemory => unreachable,
        error.Unterminated => "unterminated escape in JSON string",
        error.BadEscape => "invalid escape sequence in JSON string",
        error.ShortHex => "truncated \\uXXXX escape",
        error.BadHex => "invalid hex digit in \\uXXXX escape",
        error.SurrogateUnpaired, error.SurrogateTruncated => msg_pair,
        error.SurrogateLow => "invalid low surrogate in JSON string",
        error.SurrogateLone => "unexpected lone low surrogate in JSON string",
        error.BadCodepoint => "invalid Unicode codepoint in JSON string",
    };
}

/// The diagnostic text of a parse failure, as shown after `NDJSON parse error ...: `.
pub fn failure_message(f: json_parse.Failure) []const u8 {
    assert(f.kind != .none);
    return switch (f.kind) {
        .none, .int_overflow => unreachable,
        .unexpected_end => "unexpected end of JSON value",
        .bad_value => "unexpected token in JSON value",
        .bad_literal => "invalid JSON literal",
        .unterminated_container => "unterminated JSON array or object",
        .bad_separator => "expected ',' or closing delimiter",
        .expected_key => "expected string key in JSON object",
        .expected_colon => "expected ':' after JSON object key",
        .unterminated_string => "unterminated JSON string",
        .control_char => "unescaped control character in JSON string",
        .bad_escape => escape_message(f.escape.?),
        .bad_number => "invalid JSON number",
        .bad_fraction => "invalid fraction in JSON number",
        .bad_exponent => "invalid exponent in JSON number",
        .trailing => "unexpected trailing characters on NDJSON line",
        .depth => "JSON nesting depth exceeds limit",
        .node_limit => "JSON input exceeds node limit",
        .too_large => "JSON input is too large",
    };
}
