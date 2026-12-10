/**
 * Verified fact ledger shared by /skill.md, /llms*.txt, the Markdown mirrors
 * and the Edge semantic HTML (DESIGN_SPEC §1.6). Every entry below was checked
 * against the real source: the usage text and exit table in `src/main.zig`
 * (`usage`, lines ~198-252), `write_json` (`src/main.zig` ~1184-1239),
 * `CheckStatus.label` in `src/types.zig`, `docs/stats.json` and `README.md`.
 * Plain data only: imported by the Worker and never touches the DOM.
 */
import { GITHUB_REPO_URL, SITE_VERSION } from "../../contracts.ts";

export const TAGLINE =
  "tiger-tla is a zero-JVM TLA+ model checker with a native JIT, PlusCal, LSP 3.17 and a WebAssembly playground.";

export const SITE_DESCRIPTION =
  "tiger-tla is a zero-JVM TLA+ model checker with a native JIT, PlusCal, LSP 3.17 and a WebAssembly playground. Learn TLA+ interactively and check specs in your browser.";

/** `ttla --help` usage lines, verbatim. */
export const CLI_SUBCOMMANDS: ReadonlyArray<{ readonly usage: string; readonly summary: string }> = [
  { usage: "ttla [options] SPEC[.tla]", summary: "Model-check a spec (reads SPEC.cfg unless -config is given)." },
  { usage: "ttla mcp", summary: "MCP server (JSON-RPC 2.0 on stdio) exposing 7 tools and ttla://skill." },
  { usage: "ttla skill [--json]", summary: "Print the built-in LLM skill document (Markdown or JSON)." },
  { usage: "ttla explain <CODE|EXIT|--list> [-json]", summary: "Explain any RFC #15 error code or process exit code." },
  { usage: "ttla fix [--write] [--auto-cfg] [-json] SPEC[.tla]", summary: "Apply safe mechanical fixes and optional auto-cfg." },
  { usage: "ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]", summary: "Translate a PlusCal algorithm to TLA+." },
  { usage: "ttla conform [options] SPEC[.tla] TRACE", summary: "Check a recorded trace conforms to the spec." },
  { usage: "ttla mutate [options] SPEC[.tla]", summary: "Spec mutation testing: check whether invariants catch injected bugs." },
  { usage: "ttla quality [options] SPEC[.tla]", summary: "Run vacuity, observation, and mutation quality gates." },
  { usage: "ttla suite [options] SUITE.(json|toml|cfg)", summary: "Run a multi-spec verification manifest." },
  { usage: "ttla typecheck [-json] [-DTLA-Library=DIRS] SPEC[.tla]", summary: "Snowcat TS 1.2 static typechecker for @type: annotations." },
  { usage: "ttla lsp", summary: "Language server (LSP 3.17) over stdio for .tla and .cfg." },
  { usage: "ttla debug [--stdio | --port 4712] [-config FILE] [--explore] [SPEC[.tla]]", summary: "Time-travel DAP debugger with stepBack and live evaluate." },
  { usage: "ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]", summary: "Accepts a Java TLC command line unchanged." },
];

/**
 * Every process exit status: `CheckStatus.exit_code` + `CheckResult.exit_code`
 * (src/types.zig), `ConformKind.exit_code` (src/conform.zig), `prove_exit_code`
 * and `exit_usage` (src/main.zig), the trace exits (src/trace.zig). 17 codes.
 */
export const EXIT_STATUS: ReadonlyArray<{ readonly code: number; readonly status: string; readonly meaning: string }> = [
  { code: 0, status: "ok", meaning: "Success: every invariant, property, assumption and deadlock check passed" },
  { code: 1, status: "-", meaning: "Command-line usage error" },
  { code: 10, status: "assumption", meaning: "An ASSUME failed" },
  { code: 11, status: "deadlock", meaning: "Deadlock reached" },
  { code: 12, status: "invariant", meaning: "Safety invariant violated (also a --prove failure or a --trace invariant violation)" },
  { code: 13, status: "property / action_property", meaning: "Temporal PROPERTY or action property violated (check mode and conform)" },
  { code: 14, status: "assertion", meaning: "An Assert(...) failed" },
  { code: 20, status: "-", meaning: "conform / --trace: trace diverges from the spec" },
  { code: 21, status: "-", meaning: "conform / --trace: NDJSON trace parse or input error" },
  { code: 22, status: "-", meaning: "conform: state or depth limit exceeded" },
  { code: 23, status: "-", meaning: "--trace coverage gate failed (--require-all-actions, --require-all-fields, --max-stutters)" },
  { code: 24, status: "-", meaning: "quality, mutation, vacuity, observation, or suite gate failed" },
  { code: 75, status: "runtime_error", meaning: "Evaluation error in the spec, Init, Next, a property or constraint, or a nested expression (TLC EC 2100)" },
  { code: 76, status: "runtime_error", meaning: "Evaluation error while checking an invariant directly (TLC EC 2111)" },
  { code: 77, status: "tautology", meaning: "A temporal PROPERTY is a tautology (it can never fail)" },
  { code: 150, status: "parse_error", meaning: "TLA+ or PlusCal parse / semantic error" },
  { code: 151, status: "config_error", meaning: ".cfg configuration error" },
  { code: 255, status: "runtime_error", meaning: "Any other runtime evaluation error (also an inconclusive --prove)" },
];

/** Values of the CLI `-json` `status` field (CheckStatus.label in src/types.zig). */
export const JSON_STATUSES = [
  "ok",
  "invariant",
  "deadlock",
  "property",
  "action_property",
  "assumption",
  "assertion",
  "tautology",
  "parse_error",
  "config_error",
  "runtime_error",
] as const;

/** Keys of the CLI `-json` object (write_json in src/main.zig). NOT the WASM keys. */
export const CLI_JSON_FIELDS =
  "status, name?, message?, generated, distinct, queue, depth, init_generated, init_distinct, outdegree {min, avg, p95, max}, traces?, avg_depth?, seed? (-simulate), loop_to?, loopTo?, por_active?, por_components?, por_invisible?, por_ample_commits?, por_fallback?, symbolic_active?, symbolic_proved?, symbolic_k?, auto_sym_active?, auto_sym_blocks?, auto_sym_elems?, auto_sym_fallback?";

export const INSTALLERS: ReadonlyArray<{ readonly label: string; readonly command: string }> = [
  { label: "macOS / Linux", command: "curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh" },
  { label: "Windows (PowerShell)", command: "irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex" },
  { label: "Nix", command: "nix run github:voiys/tiger-tla -- -workers auto Spec.tla" },
  { label: "mise", command: "mise use github:voiys/tiger-tla" },
  { label: "GitHub Actions", command: `uses: voiys/tiger-tla@v${SITE_VERSION}` },
];

export const BENCHMARK = {
  host: "8-vCPU AMD EPYC Linux VM, 16 GB RAM, median of 3 runs, 8 workers (CPU)",
  geomeanVsTlc: "27.5×",
  quickSuite: "51.2 ms (17.2 MB peak RAM) for the 5-model quick suite + 3 bug gates (#1 overall), vs Java TLC 8,461.8 ms (1.26 GB)",
  suite2: "3.46 s (227 MB peak RAM) for the 12-model tlaplus/Examples suite (#1 instant-start)",
  suite2Rows: [
    { tool: "tiger-tla v0.10.1", time: "3.46 s", ram: "227 MB" },
    { tool: "tlx", time: "6.00 s", ram: "650 MB" },
    { tool: "manyan v0.22.0", time: "20.66 s", ram: "636 MB" },
    { tool: "everystate", time: "23.61 s", ram: "1,345 MB" },
    { tool: "fasttlc v0.6.1", time: "26.99 s", ram: "1,882 MB" },
    { tool: "taehoon-tlc-rs", time: "32.88 s", ram: "1,283 MB" },
    { tool: "warpspec (cold)", time: "57.94 s", ram: "1,379 MB" },
    { tool: "Java TLC v1.8.0", time: "72.3 s (11/12, 1 timeout)", ram: "2.47 GB" },
  ],
} as const;

export const RELEASE = { version: `v${SITE_VERSION}`, zig: "0.16.0", license: "MIT", repo: GITHUB_REPO_URL } as const;
