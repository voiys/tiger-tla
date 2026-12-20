import { CLI_FLAGS, CLI_FLAG_CATEGORIES, EXIT_CODES, flagSignature } from "../cli.ts";
import { FACTS, fmt } from "../../../facts.ts";
import { defineDoc, md, table } from "../support.ts";

/** One options table per category, generated from `CLI_FLAGS` so the two cannot drift. */
const optionTables = CLI_FLAG_CATEGORIES.map((category) => {
  const rows = CLI_FLAGS.filter((entry) => entry.category === category.id).map((entry) => [
    `\`${flagSignature(entry)}\``,
    entry.summary,
  ]);
  return `### ${category.label}\n\n${category.blurb}\n\n${table(["Option", "Description"], rows)}`;
}).join("\n\n");

const exitCodeTable = table(
  ["Code", "Name", "Meaning"],
  EXIT_CODES.map((entry) => [String(entry.code), entry.name, entry.meaning]),
  ["right"],
);

export const cliReference = defineDoc({
  quadrant: "reference",
  slug: "cli",
  title: "CLI reference",
  description:
    `Every ttla subcommand and option, the ${EXIT_CODES.length} exit codes, environment variables, and the JSON printed by \`-json\` for checks, \`--prove\`, \`--trace\` and \`conform\`.`,
  directAnswer:
    `Every ttla command, option, exit code and JSON field is listed here. A check takes ${CLI_FLAGS.length} options and reports its verdict through ${EXIT_CODES.length} exit codes: 0 means nothing was violated, 12 means an invariant was. ttla ${FACTS.version} also has thirteen other command forms: \`mcp\`, \`skill\`, \`explain\`, \`fix\`, \`pcal\`, \`conform\`, \`mutate\`, \`quality\`, \`suite\`, \`typecheck\`, \`lsp\`, \`debug\` and the \`java\` shim.`,
  keywords: ["cli", "flags", "options", "exit codes", "json", "subcommands", "mcp", "debug", "mutate", "typecheck", "pcal", "conform", "lsp", "usage", "environment variables"],
  order: 1,
  relatedPaths: ["/docs/reference/tla-syntax", "/docs/reference/wasm-api", "/docs/reference/lsp", "/docs/guides/migrate-from-tlc"],
  sections: [
    {
      heading: "Synopsis",
      body: md`
\`\`\`text
ttla [options] SPEC[.tla]
ttla mcp
ttla skill [--list | --guide <slug>] [--json]
ttla explain <CODE|EXIT|SLUG|--list> [-json]
ttla fix [--write] [--unicode-only] [--auto-cfg] [-json] SPEC[.tla]
ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]
ttla conform [options] SPEC[.tla] TRACE
ttla mutate [options] SPEC[.tla]
ttla quality [options] SPEC[.tla]
ttla suite [options] SUITE.(json|toml|cfg)
ttla typecheck [-json] [-DTLA-Library=DIRS] SPEC[.tla]
ttla lsp
ttla debug [--stdio | --port ${FACTS.debugger.port}] [-config FILE] [--explore] [SPEC[.tla]]
ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]
\`\`\`

${table(
  ["Form", "Purpose"],
  [
    ["`ttla SPEC`", "Check a spec against its `.cfg` file. A spec is a TLA+ module that lists the steps and the rules."],
    ["`ttla mcp`", `Run the MCP server for coding agents: JSON-RPC 2.0 on stdio, ${FACTS.mcp.tools} tools and the resource \`ttla://skill\`.`],
    ["`ttla skill`", "Print the instruction file for coding agents, as Markdown or as JSON (`--json`)."],
    ["`ttla explain CODE`", "Explain an error code (`E1001` to `E5005`), an exit code or an error slug."],
    ["`ttla fix SPEC`", "Preview mechanical fixes to a module, or apply them with `--write`."],
    ["`ttla pcal FILE`", "Translate the PlusCal algorithm in a module to TLA+."],
    ["`ttla conform SPEC TRACE`", "Decide whether the spec allows a recorded run."],
    ["`ttla mutate SPEC`", "Plant small bugs in the spec and report which ones its invariants and properties miss."],
    ["`ttla quality SPEC`", "Check for vacuous invariants, `Next` actions that never run, and predicates that are never reached."],
    ["`ttla suite FILE`", "Run every case in a manifest (`.json`, `.toml` or `.cfg`) and compare each verdict with the expected one."],
    ["`ttla typecheck SPEC`", "Check `@type:` annotations (Snowcat Type System 1.2, the Apalache annotation syntax)."],
    ["`ttla lsp`", `Run the language server (LSP ${FACTS.lspVersion}) on stdio.`],
    ["`ttla debug [SPEC]`", `Start a Debug Adapter Protocol debugger that can step backwards. It listens on ${fmt.debuggerAddress()} unless you pass \`--stdio\`.`],
    ["`ttla java ... tlc2.TLC ...`", "Run a TLC command line as a check. TLC is the Java model checker most TLA+ users run."],
  ],
)}

Options and the spec may appear in any order. Exactly one spec is accepted. The installers also link \`tiger-tla\` to \`ttla\`.
`,
    },
    {
      heading: "Spec and configuration files",
      body: md`
${table(
  ["Input", "Rule"],
  [
    ["`SPEC`", "Path to a module. `.tla` is appended when the name lacks it."],
    ["Configuration", "`SPEC.cfg` in the same directory, unless `-config FILE` is given. `.cfg` is appended when the name lacks it."],
    ["`EXTENDS` / `INSTANCE` modules", "Looked up in the spec's directory, then in `-DTLA-Library=` and `TLA_LIBRARY` directories, then among the modules built into the binary."],
    ["Missing module file", "Exit code 150."],
    ["Missing configuration file", "Exit code 151."],
  ],
)}

Built-in modules (52 total): \`Naturals\`, \`Integers\`, \`Reals\`, \`Sequences\`, \`FiniteSets\`, \`TLC\`, \`Bags\`, CommunityModules (\`FiniteSetsExt\`, \`SequencesExt\`, \`Functions\`, \`Folds\`, \`Bitwise\`, \`SVG\`, \`CSV\`, \`Json\` and others), Apalache modules (\`Apalache\`, \`Option\`, \`Variants\`) and \`TLAPS\`.
`,
    },
    {
      heading: "Options",
      body: md`
${optionTables}
`,
    },
    {
      heading: "Options accepted but not listed by --help",
      body: md`
${table(
  ["Option", "Behavior"],
  [
    ["`-continue`", "TLC's `-continue`: keep exploring after the first violation."],
    ["`-view`", "Accepted for TLC compatibility."],
    ["`-maxSetSize N`", "Accepted for TLC compatibility. N must be a positive integer."],
    ["`-gzip`", "Accepted. No effect."],
    ["`-help`, `-h`", "Same as `--help`."],
    ["`--version`", "Same as `-version`."],
    ["`--fp-mem N`", "Same as `-fpmem N`."],
    ["`-DTLA-Library DIRS`", "Space-separated form of `-DTLA-Library=DIRS`."],
    [
      "`-symbolic`, `-symbolic-depth`, `-prove`, `-triage-depth`, `-trace`, `-cache`, `-cache-dir`, `-auto-symmetry`",
      "Single-dash spellings of the double-dash options.",
    ],
  ],
)}

Any other option ends the run with \`Error: unsupported option NAME\`, the usage text and exit code 1.
`,
    },
    {
      heading: "Mode precedence",
      body: md`
These options each select a mode: \`--prove\`, \`--trace\`, \`--vacuity\` or \`--observation\`, \`--gpu\`, \`--gpu-sim\`, \`--dump-gpu-kernel\`, \`--export-btor2\`, \`--portfolio\`, \`--symbolic\`, \`--symbolic=ic3\` and \`-simulate\`. Two modes in one command exit 151. Two pairs are allowed: \`--portfolio --symbolic=ic3\` and \`--vacuity --observation\`.

Value limits: \`-workers\` 1 to 1024; \`-fp\` 0 to 130; \`--triage-depth\` and \`--max-hidden-steps\` at most 1024; \`-depth\`, \`-dfid\`, \`-maxSetSize\`, \`--checkpoint-levels\` and \`conform -limit\` at least 1; \`-fpmem\` an integer from 1 to 1,048,576 (MiB) or a fraction above 0.
`,
    },
    {
      heading: "pcal",
      body: md`
\`ttla pcal [options] FILE[.tla]\`

${table(
  ["Option", "Description"],
  [
    ["(none)", "Rewrite FILE with the translation between `\\* BEGIN TRANSLATION` and `\\* END TRANSLATION`. Create `FILE.cfg` containing `SPECIFICATION Spec` if no such file exists."],
    ["`-stdout`", "Print the translated module on stdout. Write no file."],
    ["`-nocfg`", "Never create a `.cfg` file."],
    ["`-fair`", "Add weak fairness of `Next` to `Spec` (`WF_vars(Next)`)."],
    ["`-noFair`", "Do not add fairness, including when the algorithm is declared `--fair algorithm`."],
  ],
)}

An existing \`.cfg\` is never modified. A module with no algorithm is left unchanged with exit code 0. A translation error prints \`Error: PlusCal translation failed: REASON\` and exits 150.
`,
    },
    {
      heading: "conform",
      body: md`
\`ttla conform [options] SPEC[.tla] TRACE\`

\`TRACE\` is JSON Lines (one object per line, blank lines skipped) or a single JSON array of objects. An entry is \`{"action": NAME, "state": {VAR: VALUE, ...}}\` with both keys optional, or a bare state \`{VAR: VALUE, ...}\`. When any entry of the file uses \`"action"\` or \`"state"\`, entries with neither key are skipped.

${table(
  ["Option", "Description"],
  [
    ["`-config FILE`", "Configuration file. Default: `SPEC.cfg`."],
    ["`-limit N`", "Maximum number of spec states tracked as consistent with the trace. Default: 100,000. Exceeding it exits 22."],
    ["`-strict`", "Require every spec variable in every observation. A missing variable exits 21."],
    ["`-stutter`", "Accept an observation that repeats the previous state when the line names no action."],
    ["`-noconstraints`", "Ignore `CONSTRAINT` and `ACTION_CONSTRAINT` entries of the configuration."],
    ["`-json`", "Print one JSON object instead of text."],
  ],
)}

Exit codes: 0 conforms; 20 no initial state or step matches; 21 unreadable or malformed trace; 22 limit reached; 12 an \`INVARIANT\` fails on every match; 13 a checked \`PROPERTY\` fails on every match; 10 a false \`ASSUME\`; 1 a usage error. A module or configuration that fails to load exits 255 with \`kind\` \`runtime_error\`, not 150 or 151 as in a check, and so does an evaluation error. \`conform\` never exits 11, 23, 150 or 151.
`,
    },
    {
      heading: "lsp",
      body: md`
\`ttla lsp\` takes no options. It reads and writes LSP messages with \`Content-Length\` framing on stdin and stdout until it receives \`exit\` or stdin closes. Capabilities are listed in the [LSP reference](/docs/reference/lsp).
`,
    },
    {
      heading: "java shim",
      body: md`
\`ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]\`

The shim is also selected when the executable itself is named \`java\`, or its name starts with \`ttla-java\` or \`tiger-tla-java\`.

${table(
  ["Argument before the main class", "Handling"],
  [
    ["`-cp X`, `-classpath X`, `--class-path X`, `-jar X`", "Skipped together with the value."],
    ["`-DTLA-Library=DIRS`", "Honored as a module search path."],
    ["Any other argument starting with `-`", "Skipped."],
    ["`tlc2.TLC`", "Main class. Everything after it is parsed as ttla options."],
    ["Any other main class", "`ttla java shim: unsupported main class NAME`, exit code 1."],
  ],
)}
`,
    },
    {
      heading: "mutate",
      body: md`
\`ttla mutate [options] SPEC[.tla]\`

Plants one small bug at a time in the spec and checks each changed copy. A copy that still passes is a bug your invariants and properties miss. The mutation score is the share of copies that failed.

${table(
  ["Option", "Description"],
  [
    ["`-config FILE`", "Configuration file. Default: `SPEC.cfg`."],
    ["`--max-mutants N`", "Most copies to check. Default: 128. `0` checks all."],
    ["`--timeout-ms M`", "Time budget in milliseconds. Default: 0, no limit."],
    ["`--depth-limit D`", "Search depth per copy. Default: the depth of the unchanged spec plus 4."],
    ["`--workers W`", "Worker threads. `-workers N|auto` is accepted too. Default: 1."],
    ["`--min-score P`", "Exit 24 when the mutation score is below P (0 to 100)."],
    ["`-deadlock`", "Do not check for deadlock."],
    ["`-DTLA-Library=DIRS`", "Extra module search directories."],
    ["`-json`", "Print a JSON report."],
  ],
)}

Without \`--min-score\` the command exits 0 whatever the score is.
`,
    },
    {
      heading: "quality",
      body: md`
\`ttla quality [options] SPEC[.tla]\`

Checks for vacuous invariants and \`Next\` actions that never run. With \`--observation\` it also checks that a predicate is reached. It does not run mutation testing. A failed check exits 24.

${table(
  ["Option", "Description"],
  [
    ["`-config FILE`", "Configuration file. Default: `SPEC.cfg`."],
    ["`--observation OP`", "Require that some reachable state satisfies the predicate `OP`. Repeatable."],
    ["`--no-vacuity`", "Skip the vacuity and dead-action checks. Run the observations only."],
    ["`--workers W`", "Worker threads. `-workers N|auto` is accepted too. Default: 1."],
    ["`-deadlock`", "Do not check for deadlock."],
    ["`-DTLA-Library=DIRS`", "Extra module search directories."],
    ["`-json`", "Print a JSON report."],
  ],
)}
`,
    },
    {
      heading: "suite",
      body: md`
\`ttla suite [options] SUITE.(json|toml|cfg)\`

Runs every case in a manifest. Each case names a spec and the verdict it should produce. A case that produces another verdict exits 24.

${table(
  ["Option", "Description"],
  [
    ["`--workers W`", "Default worker threads for each case. `-workers N|auto` is accepted too. Default: 1."],
    ["`--fail-fast`", "Stop after the first failing case."],
    ["`--filter SUBSTR`", "Run only the cases whose name or spec contains SUBSTR."],
    ["`-DTLA-Library=DIRS`", "Extra module search directories."],
    ["`-json`", "Print a JSON report."],
  ],
)}
`,
    },
    {
      heading: "explain and fix",
      body: md`
\`ttla explain <CODE|EXIT|SLUG|--list> [-json]\` prints what an error means, its usual cause and a fix. The argument is an error code such as \`E5003\`, an exit code such as \`12\`, or a slug such as \`invariant-violated\`. \`--list\` prints every registered code with its exit code.

\`\`\`text
E5003 (invariant-violated) - Safety invariant violated
Category:  verdict
Exit code: 12
\`\`\`

\`ttla fix [--write] [--unicode-only] [--auto-cfg] [-json] SPEC[.tla]\` rewrites Unicode operators and repairs common syntax mistakes. Without \`--write\` it prints the changes and leaves the file alone. \`--auto-cfg\` also writes an inferred \`.cfg\`.
`,
    },
    {
      heading: "debug",
      body: md`
\`ttla debug [--stdio | --port ${FACTS.debugger.port}] [-config FILE] [--explore] [SPEC[.tla]]\`

Starts a Debug Adapter Protocol server for an editor to connect to. It has two modes. By default it runs the check and loads the trace that breaks a rule, which you step through forwards and backwards. With \`--explore\`, or when the check finds no violation, it starts at \`Init\` and computes next states as you ask for them.

${table(
  ["Option", "Description"],
  [
    ["(none)", `Listen for one debugger client on TCP ${fmt.debuggerAddress()}.`],
    ["`--port N`", `Listen on port N of ${FACTS.debugger.host}.`],
    ["`--stdio`", "Speak the protocol on stdin and stdout. No socket is opened."],
    ["`--explore`", "Explore from `Init` step by step, without running the check first."],
    ["`-config FILE`", "Configuration file. Default: `SPEC.cfg`."],
  ],
)}
`,
    },
    {
      heading: "mcp",
      body: md`
\`ttla mcp\` takes no options. It is a Model Context Protocol server on stdin and stdout, for coding agents. It offers one resource, \`ttla://skill\`, the instruction file for agents, and ${FACTS.mcp.tools} tools: ${FACTS.mcp.toolNames.map((name) => `\`${name}\``).join(", ")}.
`,
    },
    {
      heading: "Environment variables",
      body: md`
${table(
  ["Variable", "Effect"],
  [
    ["`TLA_LIBRARY`", "Additional module search directories, separated by `:` (`;` on Windows). Added to the `-DTLA-Library=` directories."],
    ["`TZ`", "Time zone of the `Starting...` and `Finished` timestamps in text output."],
    ["`XDG_CACHE_HOME`", "Parent of the `--gpu` Metal archive cache, `$XDG_CACHE_HOME/ttla/metal`."],
  ],
)}

The installer script reads \`TIGER_TLA_INSTALL_DIR\` (default \`$HOME/.local/bin\`) and \`TIGER_TLA_VERSION\` (default: latest release).
`,
    },
    {
      heading: "Exit codes",
      body: md`
${exitCodeTable}

Codes 0, 10 to 14, 75 to 77, 150, 151 and 255 follow TLC. Codes 20 to 24 are ttla's own. \`ttla --help\` leaves out 14, 75, 76 and 77. With \`-json\` the exit code is the same as without it. \`ttla explain 12\` prints what a code means.
`,
    },
    {
      heading: "JSON output",
      body: md`
\`-json\` prints exactly one JSON object followed by a newline on stdout. Which object depends on the mode.

### Check result

Printed by \`ttla -json SPEC\`, including \`-simulate\`, \`--symbolic\`, \`--por\`, \`--auto-symmetry\` and \`--cache\` runs.

\`\`\`json
{"status":"invariant","name":"NoOversell","message":"Invariant NoOversell is violated.","generated":13,"distinct":12,"queue":3,"depth":5,"init_generated":1,"init_distinct":1,"outdegree":{"min":1,"avg":2,"p95":2,"max":2},"error_code":"E5003","hints":["Re-run without \`-json\` using \`--diff-trace\` to inspect the shortest counterexample.","For \`--prove\`, check whether the CTI is reachable (real bug) or needs strengthening."]}
\`\`\`

${table(
  ["Field", "Type", "Present", "Meaning"],
  [
    ["`status`", "string", "always", "Verdict. See the status table below."],
    ["`name`", "string", "violations", "The violated invariant or property."],
    ["`message`", "string", "non-`ok`, and symbolic runs", "Human-readable reason."],
    ["`generated`", "integer", "always", "States generated, counting duplicates."],
    ["`distinct`", "integer", "always", "Distinct states found."],
    ["`queue`", "integer", "always", "States left unexplored when the run ended."],
    ["`depth`", "integer", "always", "Depth of the search."],
    ["`init_generated`, `init_distinct`", "integer", "always", "Initial states generated and distinct."],
    ["`outdegree`", "object", "always", "`min`, `avg`, `p95`, `max` successors per state. All 0 on a `--cache` hit."],
    ["`error_code`", "string", "non-`ok`", "The error code, such as `E5003`. `ttla explain` describes it."],
    ["`hints`", "array of strings", "non-`ok`", "Suggested next steps for that error code."],
    ["`traces`, `avg_depth`, `seed`", "integer", "`-simulate`", "Behaviors simulated, their mean length, and the PRNG seed used."],
    ["`loop_to`, `loopTo`", "integer", "liveness violations", "Zero-based index of the state the lasso returns to; -1 when the behavior ends in stuttering. Both spellings carry the same value."],
    ["`por_active`", "boolean", "`--por`", "Whether partial-order reduction was applied."],
    ["`por_components`, `por_invisible`, `por_ample_commits`", "integer", "`por_active` true", "Action components, components invisible to the invariants, and reduced expansions."],
    ["`por_fallback`", "string", "`por_active` false", "Why the full search ran."],
    ["`symbolic_active`", "boolean", "`--symbolic`", "Always true in a symbolic run."],
    ["`symbolic_proved`", "boolean", "`--symbolic`", "True for an unbounded proof; false for a bounded result or a counterexample."],
    ["`symbolic_k`", "integer", "`--symbolic`", "Depth at which the run concluded."],
    ["`auto_sym_active`", "boolean", "`--auto-symmetry`", "Whether symmetry reduction was applied."],
    ["`auto_sym_blocks`, `auto_sym_elems`", "integer", "`auto_sym_active` true", "Symmetric constant sets found and the model values in them."],
    ["`auto_sym_fallback`", "string", "`auto_sym_active` false", "Why the unreduced search ran."],
  ],
)}

The trace, the list of steps from the start to the state that breaks the rule, is not part of this object. To get it in a file, add \`-dumpTrace json FILE\` (TLC's JSON shape) or \`--dump-itf FILE\` (ITF). Without \`-json\` the trace is printed as text.

${table(
  ["`status`", "Exit code"],
  [
    ["`ok`", "0"],
    ["`assumption`", "10"],
    ["`deadlock`", "11"],
    ["`invariant`", "12"],
    ["`property`, `action_property`", "13"],
    ["`assertion`", "14"],
    ["`tautology`", "77"],
    ["`parse_error`", "150"],
    ["`config_error`", "151"],
    ["`runtime_error`", "255, 75 or 76"],
  ],
  ["left", "right"],
)}

### --prove result

\`\`\`json
{"triage":"unreachable_strengthen_inv","proved":false,"initiation_proved":true,"consecution_proved":false,"invariants_checked":1,"message":"Consecution failed on NotFive; s0 unreachable within depth 8 (strengthen inv).","cti":{"violated_invariant":"NotFive","action":"Next","pre_state":{"x":"3"},"post_state":{"x":"5"},"diff_vars":[{"name":"x","before":"3","after":"5"}],"params":{},"reach_depth":null,"triage_depth_explored":8,"unreachable_exact":false}}
\`\`\`

${table(
  ["Field", "Type", "Meaning"],
  [
    ["`triage`", "string", "`proved`, `init_violated`, `reachable_bug`, `unreachable_strengthen_inv` or `unknown`."],
    ["`proved`", "boolean", "True only for `proved`."],
    ["`initiation_proved`", "boolean", "`Init => Inv` holds."],
    ["`consecution_proved`", "boolean", "`Inv /\\ Next => Inv'` holds."],
    ["`invariants_checked`", "integer", "Number of `INVARIANT` entries checked."],
    ["`message`", "string", "One-line summary."],
    ["`cti`", "object", "Counterexample to induction. Absent when `proved`."],
    ["`cti.violated_invariant`, `cti.action`", "string", "The invariant that fails after the step, and the action taken."],
    ["`cti.pre_state`, `cti.post_state`", "object", "Variable name to printed TLA+ value, before and after the step."],
    ["`cti.diff_vars`", "array", "`{name, before, after}` for each variable the step changed."],
    ["`cti.params`", "object", "Values of the action's bound parameters."],
    ["`cti.reach_depth`", "integer or null", "Steps from `Init` to the pre-state when reachable; otherwise null."],
    ["`cti.triage_depth_explored`", "integer", "Depth searched (`--triage-depth`)."],
    ["`cti.unreachable_exact`", "boolean", "True when the pre-state was shown unreachable outright, not only within the triage depth."],
  ],
)}

Exit code: 0 for \`proved\`; 12 for \`init_violated\`, \`reachable_bug\` and \`unreachable_strengthen_inv\`; 255 for \`unknown\`.

### --trace result

\`\`\`json
{"status":"diverged","exit_code":20,"lines_processed":3,"states_matched":2,"hidden_steps_used":0,"stutter_count":0,"diverged_line":3,"message":"Trace diverged at line 3: no transition via action 'IncX' matched (2 candidate actions enabled, max_hidden_steps=0).","violated_invariant":null,"diffs":[{"variable":"x","expected":"2","observed":"3"}],"candidate_actions":["IncX","IncY"],"covered_actions":["IncX"],"missing_actions":["IncY","Reset"],"covered_fields":["x","y"],"missing_fields":[],"matched_prefix":"State 1: <Initial predicate> [line 1]\n  /\\ x = 0\n  /\\ y = 0\nState 2: <IncX> [line 2]\n  /\\ x = 1\n"}
\`\`\`

${table(
  ["Field", "Type", "Meaning"],
  [
    ["`status`", "string", "`ok`, `diverged`, `coverage_failed`, `parse_error`, `spec_error`, `runtime_error`."],
    ["`exit_code`", "integer", "The process exit code: 0, 20, 23, 21, 150, 151 (missing or malformed configuration), 255, or 12 when an invariant fails on a matched state."],
    ["`lines_processed`, `states_matched`", "integer", "Trace lines read, and lines matched to a spec state."],
    ["`hidden_steps_used`, `stutter_count`", "integer", "Unlogged steps inserted, and lines that repeated the previous state."],
    ["`diverged_line`", "integer", "One-based line of the divergence or error; 0 when none."],
    ["`message`", "string or null", "Reason for a non-`ok` status."],
    ["`violated_invariant`", "string or null", "Invariant that failed on a matched state."],
    ["`diffs`", "array", "`{variable, expected, observed}` against the closest allowed step."],
    ["`candidate_actions`", "array of strings", "Actions enabled at the point of divergence."],
    ["`covered_actions`, `missing_actions`", "array of strings", "Actions of `Next` the trace did and did not exercise."],
    ["`covered_fields`, `missing_fields`", "array of strings", "Spec variables observed and never observed."],
    ["`matched_prefix`", "string", "The matched states, as printed in text mode."],
  ],
)}

### conform result

\`\`\`json
{"kind":"ok","matched":4,"observations":4,"ignored":0,"candidates":1}
\`\`\`

${table(
  ["Field", "Type", "Meaning"],
  [
    ["`kind`", "string", "`ok`, `init_mismatch`, `step_mismatch`, `parse_error`, `limit`, `invariant_violation`, `property_violation`, `action_property_violation`, `assumption`, `runtime_error`."],
    ["`matched`", "integer", "Observations matched before the check stopped."],
    ["`observations`", "integer", "Observations read from the trace, not counting skipped entries."],
    ["`ignored`", "integer", "Wrapped entries skipped because they had neither `action` nor `state`."],
    ["`candidates`", "integer", "Spec states consistent with the matched observations."],
    ["`ambiguous`", "boolean", "Present and `true` when `candidates > 1` or `notes` is present."],
    ["`notes`", "string", "Present when some (not all) consistent spec states violate an invariant or property."],
    ["`message`", "string", "Present for every kind except a plain `ok`."],
  ],
)}
`,
    },
  ],
});
