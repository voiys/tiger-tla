//! Built-in `SKILL.md` generator for `ttla skill` (stdout or `--json`) and the MCP
//! `ttla://skill` resource. Mirrors `tiger-tla.dev/skill.md` and documents the full
//! agent-native shell (`ttla mcp`, `ttla conform`, `ttla explain`, `ttla fix`, `--unicode`,
//! `-json`, exit codes, RFC #15 error codes, and the LLM authoring checklist).
const std = @import("std");
const assert = std.debug.assert;
const error_codes = @import("error_codes.zig");

pub const skill_version = "0.10.1";
pub const resource_uri = "ttla://skill";

pub const mcp_tool_names = [_][]const u8{
    "sany_parse",
    "sany_symbol",
    "tlc_smoke",
    "tlc_explore",
    "tlc_check",
    "ttla_conform",
    "ttla_explain",
};

pub const skill_markdown =
    \\---
    \\name: tiger-tla
    \\description: Use when writing, repairing, model checking, debugging or proving TLA+ or
    \\  PlusCal specs (.tla, .cfg), validating execution traces against a spec, or running
    \\  headless TLC/MCP checks locally or in CI without Java.
    \\version: 0.10.1
    \\---
    \\
    \\# tiger-tla (`ttla`)
    \\
    \\Single-binary TLA+ model checker in Zig with zero JVM and sub-millisecond startup.
    \\Reads standard `.tla` + `.cfg` files, accepts TLC's CLI flags, and ships an embedded
    \\MCP server (`ttla mcp`), LSP 3.17 server (`ttla lsp`), PlusCal translator (`ttla pcal`),
    \\trace conformance checker (`ttla conform` / `--trace`), symbolic k-induction (`--symbolic`),
    \\inductive prover (`--prove`), RFC #15 error explainer (`ttla explain`), and LLM auto-fixer
    \\(`ttla fix` / `--unicode`).
    \\
    \\## 1. Install (cold start)
    \\
    \\```sh
    \\command -v ttla || \
    \\  curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh
    \\ttla -version
    \\```
    \\
    \\- Windows (PowerShell):
    \\  `irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex`
    \\- Nix: `nix run github:voiys/tiger-tla -- -workers auto Spec.tla`
    \\- mise: `mise use github:voiys/tiger-tla`
    \\- GitHub Actions: `uses: voiys/tiger-tla@v0.10.1`
    \\
    \\## 2. Commands
    \\
    \\```text
    \\ttla [options] SPEC[.tla]                                  model check (reads SPEC.cfg)
    \\ttla mcp                                                   headless stdio MCP server
    \\ttla skill [--json]                                        emit this SKILL.md
    \\ttla explain <CODE|EXIT|--list> [-json]                    explain RFC #15 / exit code
    \\ttla fix [--write] [--auto-cfg] [-json] SPEC[.tla]         normalize Unicode & LLM fix-its
    \\ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]  translate PlusCal
    \\ttla conform [-config C] [-strict] [-json] SPEC TRACE      check trace conformance
    \\ttla lsp                                                   LSP 3.17 on stdio
    \\ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]      Java TLC drop-in shim
    \\```
    \\
    \\## 3. MCP server (`ttla mcp`)
    \\
    \\Stdio JSON-RPC 2.0 (supports both newline-delimited JSON and `Content-Length` framing).
    \\Configure in Claude Code, Cursor, or Codex:
    \\
    \\```json
    \\{ "mcpServers": { "tiger-tla": { "command": "ttla", "args": ["mcp"] } } }
    \\```
    \\
    \\Tools (mirrors `vscode-tlaplus` tool names for prompt portability):
    \\- `sany_parse`: parse `.tla` file or inline `source` (`unicode`, `auto_fix`) -> RFC #15 diags
    \\- `sany_symbol`: extract module symbols (variables, constants, operators, theorems, extends)
    \\- `tlc_smoke`: fast bounded smoke check (`simulate` or `dfid`) -> JSON verdict & trace
    \\- `tlc_explore`: depth-bounded state-graph & successor exploration from initial/indexed state
    \\- `tlc_check`: full model check (file or inline `tla` + optional/auto-inferred `cfg`,
    \\  `workers`, `deadlock`, `por`, `auto_symmetry`, `symbolic`, `prove`)
    \\- `ttla_conform`: validate NDJSON execution traces (`trace` or `conform` mode)
    \\- `ttla_explain`: explain any `E####` error code, slug, or numeric exit status
    \\
    \\Resource: `ttla://skill` returns this full `SKILL.md`.
    \\
    \\## 4. Pick flags
    \\
    \\| Need | Run |
    \\|---|---|
    \\| Check and parse the result | `ttla -workers auto -json Spec.tla` |
    \\| Read a counterexample | `ttla -workers auto --diff-trace Spec.tla` |
    \\| Spec uses Unicode math ops | `ttla --unicode Spec.tla` or `ttla fix --write Spec.tla` |
    \\| Missing `.cfg` file | `ttla --auto-cfg Spec.tla` or `ttla fix --auto-cfg --write Spec.tla` |
    \\| Terminating system | `-deadlock` (turns deadlock check OFF) or `CHECK_DEADLOCK FALSE` |
    \\| Re-run after editing invariants | `--cache` |
    \\| Unbounded integers / proof | `--symbolic` (BMC + k-induction) or `--prove` |
    \\| Interchangeable processes | `--auto-symmetry` |
    \\| State space > RAM | `-store /tmp/st -fpmem 64 -checkpoint 15`, `-recover /tmp/st` |
    \\| Random walks | `-simulate num=1000 -depth 100` |
    \\| Validate NDJSON log | `--trace run.ndjson Spec.tla` or `ttla conform Spec.tla run.ndjson` |
    \\| Extra module dirs | `-DTLA-Library=dirA:dirB` (`;` on Windows) |
    \\
    \\## 5. Output contract, exit codes & RFC #15 error codes
    \\
    \\`-json` emits one JSON object on stdout with `status`, `name?`, `message?`, `error_code?`,
    \\`hints?`, `generated`, `distinct`, `queue`, `depth`, `init_generated`, `init_distinct`,
    \\`outdegree`, and optional `loop_to`/`por_*`/`symbolic_*`/`auto_sym_*` fields. Check `$?`.
    \\
    \\| Exit | Code | Meaning |
    \\|---:|---|---|
    \\| 0 | `E0000` | Success: every invariant, property, assumption, and deadlock passed |
    \\| 1 | `E5020` | Command-line usage error |
    \\| 10 | `E5001` | An `ASSUME` failed |
    \\| 11 | `E5002` | Deadlock reached |
    \\| 12 | `E5003` | Safety `INVARIANT` violated (or `--prove` CTI / `--trace` inv failure) |
    \\| 13 | `E5004` | Temporal `PROPERTY` or `action_property` (`E5005`) violated |
    \\| 14 | `E5006` | `Assert(...)` failed |
    \\| 20 | `E5010` | Trace diverges from spec (`conform`, `--trace`) |
    \\| 21 | `E5011` | Trace file parse or input error |
    \\| 22 | `E5012` | `conform` state candidate limit exceeded |
    \\| 23 | `E5013` | `--trace` coverage gate failed |
    \\| 75 | `E3001` | Evaluation error in spec/action/nested expression (TLC EC 2100) |
    \\| 76 | `E3002` | Evaluation error in invariant (TLC EC 2111) |
    \\| 77 | `E5007` | Temporal property is a tautology |
    \\| 150 | `E1001` | Parse (`E1001`-`E1010`) or semantic/SANY (`E4200`-`E4205`) error |
    \\| 151 | `E2002` | `.cfg` error (`E2001` missing, `E2004` unassigned const, `E2006` undef) |
    \\| 255 | `E3099` | General runtime error or inconclusive `--prove` |
    \\
    \\Key RFC #15 SANY semantic codes: `E4200` undefined symbol, `E4201` arity mismatch,
    \\`E4202` level error (primed var in invariant or `f[k]' = v`), `E4203` missing `UNCHANGED`.
    \\Run `ttla explain <CODE|EXIT>` or `ttla explain --list -json` for full details.
    \\
    \\## 6. Verification loop
    \\
    \\1. **Scope.** Name variables, actions, `TypeOK`, one safety invariant, tiny constants (2-3).
    \\2. **Skeleton.** `Init` assigns every variable; every action primes or `UNCHANGED`s every var.
    \\3. **Check.** `ttla -workers auto -json Spec.tla; echo $?`. Fix 150/151 first (`ttla fix`).
    \\4. **Mutate to falsify.** Break a guard on purpose; confirm exit 12/13 on the expected `name`,
    \\   then revert. If the mutant still exits 0, the invariant is vacuous or action unreachable.
    \\5. **Liveness last.** Add `Spec == Init /\ [][Next]_vars /\ WF_vars(Next)` + `PROPERTY`.
    \\6. **Report with bounds.** Cite constants, `status`, `distinct`, `depth`, and exit code.
    \\
    \\## 7. Minimal verified example
    \\
    \\```tla
    \\---- MODULE Counter ----
    \\EXTENDS Naturals
    \\CONSTANT Max
    \\VARIABLES x, done
    \\vars == <<x, done>>
    \\Init == x = 0 /\ done = FALSE
    \\Step == x < Max /\ x' = x + 1 /\ UNCHANGED done
    \\Finish == x = Max /\ ~done /\ done' = TRUE /\ UNCHANGED x
    \\Next == Step \/ Finish
    \\Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
    \\TypeOK == x \in 0..Max /\ done \in BOOLEAN
    \\EventuallyDone == <>done
    \\====
    \\```
    \\
    \\```text
    \\CONSTANT Max = 3
    \\SPECIFICATION Spec
    \\INVARIANT TypeOK
    \\PROPERTY EventuallyDone
    \\CHECK_DEADLOCK FALSE
    \\```
    \\
    \\## 8. LLM authoring checklist & top pitfalls
    \\
    \\1. **ASCII TLA+ operators:** Use `/\`, `\/`, `/=`, `=`, `\in`, `==`, `<<>>` — NOT `&&`,
    \\   `||`, `!=`, `:=`, or `==` for equality. For Unicode ops, use `--unicode` or `ttla fix`.
    \\2. **Module framing:** Start with `---- MODULE Name ----` and end with `====` (no fences).
    \\3. **Align bullet lists:** Every `/\` or `\/` in a junction list needs the exact column.
    \\4. **All variables constrained:** Each `Next` disjunct primes or `UNCHANGED`s every var.
    \\5. **Updating functions:** Write `f' = [f EXCEPT ![k] = v]`, NEVER `f[k]' = v` (`E4202`).
    \\6. **1-indexed sequences:** `seq[1]`..`seq[Len(seq)]`; guard `Head`/`Tail` (`Len > 0`).
    \\7. **Definition order & EXTENDS:** Define helpers before callers; add `EXTENDS Naturals`,
    \\   `Sequences`, `FiniteSets`, `TLC` as needed (`E4200`).
    \\8. **Fairness & deadlocks:** Add `WF_vars`/`SF_vars` for liveness (`E5004`); pass `-deadlock`
    \\   or `CHECK_DEADLOCK FALSE` for terminating specs (`E5002`).
    \\9. **Bind every CONSTANT** in `.cfg` (`E2004`) and keep sets finite (or use `--symbolic`).
    \\
;

comptime {
    assert(skill_markdown.len > 1000);
    assert(mcp_tool_names.len == 7);
}

pub fn write_skill_markdown(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(skill_markdown.len > 1000);
    assert(resource_uri.len > 0);
    try w.writeAll(skill_markdown);
}

pub fn write_skill_json(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(skill_markdown.len > 1000);
    assert(mcp_tool_names.len == 7);
    try w.writeAll("{\"name\":\"tiger-tla\",\"version\":");
    try error_codes.write_json_string(w, skill_version);
    try w.writeAll(",\"uri\":");
    try error_codes.write_json_string(w, resource_uri);
    try w.writeAll(",\"mimeType\":\"text/markdown\",\"tools\":[");
    for (mcp_tool_names, 0..) |t, i| {
        if (i > 0) try w.writeByte(',');
        try error_codes.write_json_string(w, t);
    }
    try w.writeAll("],\"content\":");
    try error_codes.write_json_string(w, skill_markdown);
    try w.writeAll("}\n");
}

pub const skill_usage =
    \\Usage: ttla skill [--json|-json]
    \\
    \\Emit the built-in tiger-tla agent SKILL.md to stdout (e.g. `ttla skill > SKILL.md`).
    \\
;

/// CLI entry point for `ttla skill [--json]`.
pub fn run_skill_cli(argv: []const []const u8, w: *std.Io.Writer) std.Io.Writer.Error!u8 {
    assert(argv.len < std.math.maxInt(u32));
    assert(skill_markdown.len > 1000);
    var json_out = false;
    for (argv) |arg| {
        if (std.mem.eql(u8, arg, "--json") or std.mem.eql(u8, arg, "-json")) {
            json_out = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-help") or
            std.mem.eql(u8, arg, "-h"))
        {
            try w.writeAll(skill_usage);
            return 0;
        } else {
            try w.print("Error: unsupported skill option {s}\n{s}", .{ arg, skill_usage });
            return 1;
        }
    }
    if (json_out) {
        try write_skill_json(w);
    } else {
        try write_skill_markdown(w);
    }
    return 0;
}

// ---- unit tests ----

const testing = std.testing;

test "skill: emits valid markdown and JSON covering MCP tools, explain, conform, and checklist" {
    const gpa = testing.allocator;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    try testing.expectEqual(@as(u8, 0), try run_skill_cli(&.{}, &aw.writer));
    const md = aw.written();
    try testing.expect(std.mem.startsWith(u8, md, "---\nname: tiger-tla\n"));
    try testing.expect(std.mem.indexOf(u8, md, "ttla mcp") != null);
    try testing.expect(std.mem.indexOf(u8, md, "ttla conform") != null);
    try testing.expect(std.mem.indexOf(u8, md, "ttla explain") != null);
    try testing.expect(std.mem.indexOf(u8, md, "ttla://skill") != null);
    try testing.expect(std.mem.indexOf(u8, md, "E4200") != null);
    for (mcp_tool_names) |tool| {
        try testing.expect(std.mem.indexOf(u8, md, tool) != null);
    }

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_skill_cli(&.{"--json"}, &aw.writer));
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("tiger-tla", parsed.value.object.get("name").?.string);
    try testing.expectEqualStrings("ttla://skill", parsed.value.object.get("uri").?.string);
    try testing.expectEqual(@as(usize, 7), parsed.value.object.get("tools").?.array.items.len);
    try testing.expectEqualStrings(skill_markdown, parsed.value.object.get("content").?.string);

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 1), try run_skill_cli(&.{"--bogus"}, &aw.writer));
}
