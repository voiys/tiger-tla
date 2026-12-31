/**
 * CLI tables shared by /skill.md, /llms*.txt, the Markdown mirrors and the
 * Edge semantic HTML. Only what is local to the CLI lives here (subcommands,
 * exit statuses, -json keys), each checked against the real source: the usage
 * text in `../src/main.zig` (`usage`, ~line 246), `write_json` (`../src/main.zig`)
 * plus `write_check_json_fields` (`../src/error_codes.zig:1024`),
 * `CheckStatus` in `../src/types.zig`. Every product fact (version, install
 * commands, benchmark numbers, ports, counts) comes from `src/facts.ts`.
 * Plain data only: imported by the Worker and never touches the DOM.
 */
import { CLAIMS, FACTS, fmt } from "../../facts.ts";

/** Where every benchmark number lives (DESIGN.md §6 v3): summaries link here instead of quoting numbers. */
export const BENCHMARKS_PATH = "/docs/explanation/benchmarks";

/** `CLAIMS.benchmarkPointer` split into its lead-in and the words that carry the link. */
export const BENCHMARK_POINTER: { readonly before: string; readonly linkText: string } = (() => {
  const text = CLAIMS.benchmarkPointer;
  const at = text.indexOf(". ");
  if (at === -1) throw new Error(`CLAIMS.benchmarkPointer has no second sentence: ${text}`);
  return { before: text.slice(0, at + 1), linkText: text.slice(at + 2).replace(/\.$/, "") };
})();

/** Meta description for the home page and its Markdown mirror. */
export const SITE_DESCRIPTION = CLAIMS.metaDescription;

/** `ttla --help` usage lines, verbatim (../src/main.zig usage text). */
export const CLI_SUBCOMMANDS: ReadonlyArray<{ readonly usage: string; readonly summary: string }> = [
  { usage: "ttla [options] SPEC[.tla]", summary: "Model-check a spec (reads SPEC.cfg unless -config is given)." },
  { usage: "ttla mcp", summary: `MCP server (JSON-RPC 2.0 on stdio) exposing ${FACTS.mcp.tools} tools and ttla://skill.` },
  { usage: "ttla skill [--list | --guide <slug>] [--json]", summary: "Print the built-in LLM skill document or a deep guide (Markdown or JSON)." },
  // `ttla --help` (main.zig:251) omits SLUG; `ttla explain --help` (error_codes.zig:1163) and `lookup_code` (error_codes.zig:793) take it.
  { usage: "ttla explain <CODE|EXIT|SLUG|--list> [-json]", summary: "Explain any RFC #15 error code, process exit code or error slug." },
  { usage: "ttla fix [--write] [--auto-cfg] [-json] SPEC[.tla]", summary: "Apply safe mechanical fixes and optional auto-cfg." },
  { usage: "ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]", summary: "Translate a PlusCal algorithm to TLA+." },
  { usage: "ttla conform [options] SPEC[.tla] TRACE", summary: "Check a recorded trace conforms to the spec." },
  { usage: "ttla mutate [options] SPEC[.tla]", summary: "Spec mutation testing: check whether invariants catch injected bugs." },
  { usage: "ttla quality [options] SPEC[.tla]", summary: "Run vacuity and observation quality gates." },
  { usage: "ttla suite [options] SUITE.(json|toml|cfg)", summary: "Run a multi-spec verification manifest." },
  { usage: "ttla typecheck [-json] [-DTLA-Library=DIRS] SPEC[.tla]", summary: "Snowcat TS 1.2 static typechecker for @type: annotations." },
  { usage: "ttla lsp", summary: `Language server (LSP ${FACTS.lspVersion}) over stdio for .tla and .cfg.` },
  {
    usage: `ttla debug [--stdio | --port ${FACTS.debugger.port}] [-config FILE] [--explore] [SPEC[.tla]]`,
    summary: `Time-travel DAP debugger with stepBack and live evaluate. Listens on ${fmt.debuggerAddress()} unless --stdio.`,
  },
  { usage: "ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]", summary: "Accepts a Java TLC command line unchanged." },
];

/**
 * Every process exit status: `CheckStatus.exit_code` + `CheckResult.exit_code`
 * (src/types.zig), `ConformKind.exit_code` (src/conform.zig), `prove_exit_code`
 * and `exit_usage` (src/main.zig), the trace exits (src/trace.zig). 18 codes.
 */
export const EXIT_STATUS: ReadonlyArray<{ readonly code: number; readonly status: string; readonly meaning: string }> = [
  { code: 0, status: "ok", meaning: "Success: every invariant, property, assumption and deadlock check passed" },
  { code: 1, status: "-", meaning: "Command-line usage error, or a `typecheck` type error" },
  { code: 10, status: "assumption", meaning: "An ASSUME failed" },
  { code: 11, status: "deadlock", meaning: "Deadlock reached" },
  { code: 12, status: "invariant", meaning: "Safety invariant violated (also a --prove failure or a --trace invariant violation)" },
  { code: 13, status: "property / action_property", meaning: "Temporal PROPERTY or action property violated (check mode and conform)" },
  { code: 14, status: "assertion", meaning: "An Assert(...) failed" },
  { code: 20, status: "-", meaning: "conform / --trace: trace diverges from the spec" },
  { code: 21, status: "-", meaning: "conform / --trace: NDJSON trace parse or input error" },
  { code: 22, status: "-", meaning: "conform: candidate state limit exceeded (-limit N); observe: log schema is ambiguous" },
  { code: 23, status: "-", meaning: "--trace coverage gate failed (--require-all-actions, --require-all-fields, --max-stutters)" },
  { code: 24, status: "-", meaning: "quality, mutation, vacuity, observation, or suite gate failed" },
  { code: 75, status: "runtime_error", meaning: "Evaluation error in the spec, Init, Next, a property or constraint, or a nested expression (TLC EC 2100)" },
  { code: 76, status: "runtime_error", meaning: "Evaluation error while checking an invariant directly (TLC EC 2111)" },
  { code: 77, status: "tautology", meaning: "A temporal PROPERTY is a tautology (it can never fail)" },
  { code: 150, status: "parse_error", meaning: "TLA+ or PlusCal parse / semantic error" },
  { code: 151, status: "config_error", meaning: ".cfg configuration error" },
  { code: 255, status: "runtime_error", meaning: "Any other runtime evaluation error (also an inconclusive --prove)" },
];

/**
 * Keys of the CLI `-json` object: `write_json` in src/main.zig, then
 * `write_check_json_fields` in src/error_codes.zig (`error_code`, `hints`, only
 * when the result maps to an error code). NOT the WASM keys. No trace: use
 * `-dumpTrace json FILE` or `--dump-itf FILE` for that.
 */
export const CLI_JSON_FIELDS =
  "status, name?, message?, generated, distinct, queue, depth, init_generated, init_distinct, outdegree {min, avg, p95, max}, traces?, avg_depth?, seed? (-simulate), loop_to?, loopTo?, por_active?, por_components?, por_invisible?, por_ample_commits?, por_fallback?, symbolic_active?, symbolic_proved?, symbolic_k?, auto_sym_active?, auto_sym_blocks?, auto_sym_elems?, auto_sym_fallback?, error_code?, hints?";

