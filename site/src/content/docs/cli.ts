/**
 * The CLI dataset: every flag in the usage text of `src/main.zig` and every
 * exit code the binary can return: the 14 the usage text lists plus 14, 75,
 * 76 and 77, which it omits (`CheckStatus.exit_code` and
 * `CheckResult.exit_code` in `src/types.zig`). The interactive command
 * builder, the `/docs/reference/cli` article and the agent skill all
 * read from here.
 *
 * Checked against the release named by FACTS.version: each `example` parses,
 * and every exit code below was produced by a real run or is asserted by a
 * unit test in `src/types.zig`.
 */
import type { CliFlagDef, ExitCodeEntry } from "../../contracts.ts";
import { FACTS } from "../../facts.ts";

export type CliFlagCategory = CliFlagDef["category"];

export const CLI_FLAG_CATEGORIES: ReadonlyArray<{ readonly id: CliFlagCategory; readonly label: string; readonly blurb: string }> = [
  { id: "core", label: "Checking", blurb: "What to check and how the search runs." },
  { id: "output", label: "Output", blurb: "What gets printed and in which format." },
  { id: "storage", label: "Disk store and checkpoints", blurb: "Keep the search on disk, bound RAM, resume later." },
  { id: "proof", label: "Reductions and proofs", blurb: "Opt-in ways to check less, or to prove more." },
  { id: "trace", label: "Trace validation", blurb: "Check a recorded execution against the spec." },
  { id: "compat", label: "TLC compatibility", blurb: "Accepted so existing TLC command lines keep working." },
];

export const CLI_FLAGS: ReadonlyArray<CliFlagDef> = [
  // --- core ---------------------------------------------------------------
  {
    flag: "-config",
    arg: "FILE",
    category: "core",
    summary: "The configuration file to use: it names the rules to check and gives the constants their values. Default: `SPEC.cfg` next to the spec. `.cfg` is appended when the name lacks it.",
    example: "ttla -config Small.cfg Spec.tla",
  },
  {
    flag: "-workers",
    arg: "N|auto",
    category: "core",
    summary: `Run the search on N threads, 1 to 1024. \`auto\` uses one per core. Default: 1. A run uses at most ${FACTS.limits.generalWorkersMax}, and at most ${FACTS.limits.bitpackWorkersMax} on the \`bitpack\` tier.`,
    example: "ttla -workers auto Spec.tla",
  },
  {
    flag: "-deadlock",
    category: "core",
    summary: "Do not report a deadlock (a state where no step can run). Same effect as `CHECK_DEADLOCK FALSE` in the `.cfg`.",
    example: "ttla -deadlock Spec.tla",
  },
  {
    flag: "-simulate",
    arg: "[PARAMS]",
    category: "core",
    summary:
      "Follow random runs of the spec instead of visiting every state. Optional comma-separated PARAMS: `num=N`, `file=PREFIX`, `stats=none|basic|full`.",
    example: "ttla -simulate num=1000 -depth 50 Spec.tla",
  },
  {
    flag: "-depth",
    arg: "N",
    category: "core",
    summary: "Stop each random run of `-simulate` after N steps. Default: 100.",
    example: "ttla -simulate -depth 50 Spec.tla",
  },
  {
    flag: "-seed",
    arg: "N",
    category: "core",
    summary: "Seed for the random choices of `-simulate`. The same seed reproduces the same run.",
    example: "ttla -simulate num=100 -seed 7 Spec.tla",
  },
  {
    flag: "-aril",
    arg: "N",
    category: "core",
    summary: "Adjusts the seed of `-simulate`, as TLC's `-aril` does.",
    example: "ttla -simulate -seed 7 -aril 3 Spec.tla",
  },
  {
    flag: "-dfid",
    arg: "N",
    category: "core",
    summary: "Stop the search N steps from the start.",
    example: "ttla -dfid 20 Spec.tla",
  },
  {
    flag: "--tier",
    arg: "auto|general|bitpack|compare",
    category: "core",
    summary:
      "How states are stored. `auto` (default) picks a tier, `general` and `bitpack` force one, `compare` runs both and reports a mismatch.",
    example: "ttla --tier general Spec.tla",
  },
  {
    flag: "--cache",
    category: "core",
    summary:
      "Remember the result of a check. An unchanged spec returns its stored result, and when only invariants changed the stored state space is reused.",
    example: "ttla --cache Spec.tla",
  },
  {
    flag: "--cache-dir",
    arg: "DIR",
    category: "core",
    summary: "Directory for `--cache`. Default: `.tgr_cache`. Implies `--cache`.",
    example: "ttla --cache-dir .ci/tgr_cache Spec.tla",
  },
  {
    flag: "-DTLA-Library=",
    arg: "DIRS",
    category: "core",
    summary:
      "Extra directories searched for `EXTENDS` and `INSTANCE` modules, separated by `:` (`;` on Windows). The `TLA_LIBRARY` environment variable adds more.",
    example: "ttla -DTLA-Library=./modules Spec.tla",
  },
  {
    flag: "--exact-keys",
    category: "core",
    summary: "Compare whole states when two have the same fingerprint (the hash stored for each state), instead of trusting the fingerprint alone.",
    example: "ttla --exact-keys Spec.tla",
  },
  {
    flag: "--gpu",
    category: "core",
    summary: "Run the breadth-first search on an Apple Silicon GPU through Metal. No liveness checking. Falls back to the CPU engine.",
    example: "ttla --gpu Spec.tla",
  },
  {
    flag: "--gpu-sim",
    category: "core",
    summary: "Run the GPU search kernel in a CPU simulator that produces the same bits.",
    example: "ttla --gpu-sim Spec.tla",
  },
  {
    flag: "--dump-gpu-kernel",
    arg: "msl|cuda [FILE]",
    category: "core",
    summary: "Write the generated GPU search kernel, as MSL 3.1 or CUDA C++, to FILE or stdout.",
    example: "ttla --dump-gpu-kernel msl Spec.tla",
  },
  {
    flag: "--unicode",
    category: "core",
    summary: "Accept Unicode TLA+ operators such as `∧`, `∨`, `∈`, `∀` and `∃`. They are normalized in memory before checking; the file is not changed.",
    example: "ttla --unicode Spec.tla",
  },
  {
    flag: "--auto-cfg",
    category: "core",
    summary: "Infer a configuration when `SPEC.cfg` is missing.",
    example: "ttla --auto-cfg Spec.tla",
  },
  {
    flag: "--help",
    category: "core",
    summary: "Print the usage text and exit 0. Aliases: `-help`, `-h`.",
    example: "ttla --help",
  },
  {
    flag: "-version",
    category: "core",
    summary: `Print \`ttla ${FACTS.version} (tiger-tla)\` and exit 0. Alias: \`--version\`.`,
    example: "ttla -version",
  },

  // --- output -------------------------------------------------------------
  {
    flag: "-json",
    category: "output",
    summary: "Print one JSON result object on stdout instead of TLC-style text. The verdict is still the exit code.",
    example: "ttla -json Spec.tla",
  },
  {
    flag: "--diff-trace",
    category: "output",
    summary: "In a trace, print only the variables that changed at each step. State 1 is printed in full.",
    example: "ttla --diff-trace Spec.tla",
  },
  {
    flag: "-dump",
    arg: "[dot] FILE",
    category: "output",
    summary: "Write every distinct state the check reached to FILE as text. With `dot`, write the state graph as Graphviz DOT.",
    example: "ttla -dump dot graph.dot Spec.tla",
  },
  {
    flag: "-dumpTrace",
    arg: "FMT FILE",
    category: "output",
    summary: "Write the trace of a broken rule to FILE in `json`, `tla`, `cbor`, `dot`, `tlcaction` or `tlc` format.",
    example: "ttla -dumpTrace cbor trace.cbor Spec.tla",
  },
  {
    flag: "-loadTrace",
    arg: "FMT FILE",
    category: "output",
    summary: "Check only the trace in FILE (`json` or `tlc` format) instead of searching the whole spec.",
    example: "ttla -loadTrace json trace.json Spec.tla",
  },
  {
    flag: "--dump-itf",
    arg: "FILE",
    category: "output",
    summary: "Write the trace of a broken rule to FILE as ITF JSON, the trace format of Apalache and Quint (ADR-015).",
    example: "ttla --dump-itf trace.itf.json Spec.tla",
  },
  {
    flag: "--dump-mermaid",
    arg: "FILE",
    category: "output",
    summary: "Write the trace of a broken rule to FILE as a Mermaid `stateDiagram-v2` or `sequenceDiagram`.",
    example: "ttla --dump-mermaid trace.mmd Spec.tla",
  },
  {
    flag: "--mermaid-style",
    arg: "state|sequence",
    category: "output",
    summary: "Mermaid diagram style for `--dump-mermaid`: `state` (default) or `sequence`.",
    example: "ttla --dump-mermaid trace.mmd --mermaid-style sequence Spec.tla",
  },
  {
    flag: "--dump-svg",
    arg: "FILE",
    category: "output",
    summary: "Write the trace of a broken rule (or `AnimView` / `SVG.tla` frames) to FILE as standalone SVG.",
    example: "ttla --dump-svg trace.svg Spec.tla",
  },
  {
    flag: "--svg-theme",
    arg: "dark|light",
    category: "output",
    summary: "Color theme for `--dump-svg`: `dark` (default) or `light`.",
    example: "ttla --dump-svg trace.svg --svg-theme light Spec.tla",
  },
  {
    flag: "-tool",
    category: "output",
    summary: "Wrap each message in TLC's `-tool` framing (`@!@!@STARTMSG` / `@!@!@ENDMSG`) for programs that parse TLC output.",
    example: "ttla -tool Spec.tla",
  },
  {
    flag: "-terse",
    category: "output",
    summary: "Quieter output: no `Print` echo and no `--por`, `--auto-symmetry` or `--symbolic` notice line.",
    example: "ttla -terse Spec.tla",
  },
  {
    flag: "-nowarning",
    category: "output",
    summary: "Print no warnings.",
    example: "ttla -nowarning Spec.tla",
  },
  {
    flag: "--perf-report",
    category: "output",
    summary: "Print a performance summary of the run and a GitHub issue URL to attach it to. The summary contains no spec source.",
    example: "ttla --perf-report Spec.tla",
  },

  // --- storage ------------------------------------------------------------
  {
    flag: "-store",
    arg: "DIR",
    category: "storage",
    summary: "Keep the queue of unexplored states on disk, in DIR, instead of in RAM. It is written in checksummed 64 KiB chunks.",
    example: "ttla -workers auto -store /tmp/tla-state Spec.tla",
  },
  {
    flag: "-fpmem",
    arg: "N|F",
    category: "storage",
    summary:
      "Cap the RAM used for fingerprints (the hashes of states already seen) when `-store` is on. N is MiB; a fraction 0 < F < 1 is read as F × 4096 MiB. Alias: `--fp-mem`.",
    example: "ttla -store /tmp/tla-state -fpmem 64 Spec.tla",
  },
  {
    flag: "-checkpoint",
    arg: "M",
    category: "storage",
    summary: "Save the state of the search every M minutes, so a stopped run can resume with `-recover`. Checkpoints are written atomically. `0` disables.",
    example: "ttla -store /tmp/tla-state -checkpoint 15 Spec.tla",
  },
  {
    flag: "--checkpoint-levels",
    arg: "N",
    category: "storage",
    summary: "Save the state of the search every N levels of the breadth-first search. Checkpoints are written atomically.",
    example: "ttla -store /tmp/tla-state --checkpoint-levels 2 Spec.tla",
  },
  {
    flag: "-recover",
    arg: "DIR",
    category: "storage",
    summary: "Resume a check from the checkpoint in DIR, after verifying it.",
    example: "ttla -workers auto -recover /tmp/tla-state Spec.tla",
  },

  // --- proof --------------------------------------------------------------
  {
    flag: "--por",
    category: "proof",
    summary:
      "Skip orders of independent steps that end in the same state (partial-order reduction, Mode B). For invariant and deadlock checks. Prints the reason when it falls back to the full search.",
    example: "ttla --por Spec.tla",
  },
  {
    flag: "--auto-symmetry",
    category: "proof",
    summary:
      "Store one state for each group of states that differ only by swapping interchangeable values (symmetry reduction). ttla finds the sets of interchangeable model values itself. For invariant and deadlock checks.",
    example: "ttla --auto-symmetry Spec.tla",
  },
  {
    flag: "--symbolic",
    category: "proof",
    summary: "Reason about the rules with a solver instead of visiting states one by one: bounded model checking plus k-induction over linear integer arithmetic and Booleans. The solver is part of the binary.",
    example: "ttla --symbolic Spec.tla",
  },
  {
    flag: "--symbolic=ic3",
    category: "proof",
    summary: "Check the spec with an external IC3/PDR solver that you install yourself: `rIC3`, `pono`, `bitwuzla`, `avr` or `btormc`. ttla exports a finite-domain spec to BTOR2 for it.",
    example: "ttla --symbolic=ic3 Spec.tla",
  },
  {
    flag: "--symbolic-depth",
    arg: "N",
    category: "proof",
    summary: "How many steps `--symbolic` unrolls at most (its BMC and k-induction depth). Default: 32.",
    example: "ttla --symbolic --symbolic-depth 64 Spec.tla",
  },
  {
    flag: "--export-btor2",
    arg: "FILE",
    category: "proof",
    summary: "Write a finite-domain spec to FILE in BTOR2, a hardware model-checking format.",
    example: "ttla --export-btor2 model.btor2 Spec.tla",
  },
  {
    flag: "--ic3-solver",
    arg: "PATH",
    category: "proof",
    summary: "Path to an external BTOR2/IC3 solver binary. Implies `--symbolic=ic3`.",
    example: "ttla --ic3-solver rIC3 Spec.tla",
  },
  {
    flag: "--portfolio",
    category: "proof",
    summary: "Look for a bug several ways at once: guided bug-hunter threads race the exhaustive search, and IC3 as well when `--symbolic=ic3` is also given.",
    example: "ttla --portfolio -workers auto Spec.tla",
  },
  {
    flag: "--hunters",
    arg: "N",
    category: "proof",
    summary: "Number of guided bug-hunter threads for `--portfolio`. Default: 2 when `-workers` is 2 or more.",
    example: "ttla --portfolio --hunters 4 -workers 8 Spec.tla",
  },
  {
    flag: "--prove",
    category: "proof",
    summary:
      "Try to prove an invariant without visiting every state. It checks that the invariant holds at the start (`Init => Inv`) and that every step keeps it (`Inv /\\ Next => Inv'`), and says whether a step that breaks it can be reached.",
    example: "ttla --prove Spec.tla",
  },
  {
    flag: "--triage-depth",
    arg: "N",
    category: "proof",
    summary: "How many steps from `Init` `--prove` searches to decide whether a counterexample can be reached. Default: 8, maximum 1024.",
    example: "ttla --prove --triage-depth 16 Spec.tla",
  },
  {
    flag: "--vacuity",
    category: "proof",
    summary: "Catch a check that passes for the wrong reason: an `Init` that allows no state, an invariant that is vacuous (its condition never applies) and `Next` actions that never run. Exits 24 when it finds one.",
    example: "ttla --vacuity Spec.tla",
  },
  {
    flag: "--observation",
    arg: "OP",
    category: "proof",
    summary: "Check that some reachable state satisfies the predicate `OP`. Repeatable. Exits 24 when none does.",
    example: "ttla --observation ReachedCommit Spec.tla",
  },

  // --- trace --------------------------------------------------------------
  {
    flag: "--trace",
    arg: "FILE|-",
    category: "trace",
    summary: "Check a recorded trace (a log of a real run, as NDJSON or ITF) against the spec. `-` reads it from stdin.",
    example: "ttla --trace trace.ndjson Spec.tla",
  },
  {
    flag: "--trace-format",
    arg: "auto|ndjson|itf",
    category: "trace",
    summary: "Input trace format for `--trace`: `auto` (default), `ndjson`, or ADR-015 `itf`.",
    example: "ttla --trace trace.itf.json --trace-format itf Spec.tla",
  },
  {
    flag: "--max-hidden-steps",
    arg: "N",
    category: "trace",
    summary: "Allow up to N spec steps the trace does not show between two of its lines. Default: 0, maximum 1024.",
    example: "ttla --trace trace.ndjson --max-hidden-steps 2 Spec.tla",
  },
  {
    flag: "--require-all-actions",
    category: "trace",
    summary: "Fail with exit code 23 when some action of `Next` never runs in the trace.",
    example: "ttla --trace trace.ndjson --require-all-actions Spec.tla",
  },
  {
    flag: "--require-all-fields",
    category: "trace",
    summary: "Fail with exit code 23 when some spec variable never appears in the trace.",
    example: "ttla --trace trace.ndjson --require-all-fields Spec.tla",
  },
  {
    flag: "--max-stutters",
    arg: "N",
    category: "trace",
    summary: "Fail with exit code 23 when the trace has more than N stuttering steps (consecutive lines with no state change).",
    example: "ttla --trace trace.ndjson --max-stutters 0 Spec.tla",
  },

  // --- compat -------------------------------------------------------------
  {
    flag: "-cleanup",
    category: "compat",
    summary: "Accepted for TLC compatibility. No effect.",
    example: "ttla -cleanup Spec.tla",
  },
  {
    flag: "-noGenerateSpecTE",
    category: "compat",
    summary: "Accepted for TLC compatibility. No effect.",
    example: "ttla -noGenerateSpecTE Spec.tla",
  },
  {
    flag: "-metadir",
    arg: "DIR",
    category: "compat",
    summary: "TLC's metadata directory. Checkpoints are written here when `-store` is not given.",
    example: "ttla -metadir states -checkpoint 15 Spec.tla",
  },
  {
    flag: "-fp",
    arg: "N",
    category: "compat",
    summary: "TLC's fingerprint polynomial index, 0 to 130. Accepted; no effect on the result.",
    example: "ttla -fp 7 Spec.tla",
  },
  {
    flag: "-fpbits",
    arg: "N",
    category: "compat",
    summary: "Accepted for TLC compatibility. No effect on the result.",
    example: "ttla -fpbits 1 Spec.tla",
  },
  {
    flag: "-coverage",
    arg: "N",
    category: "compat",
    summary: "Accepted for TLC compatibility. No effect on the result.",
    example: "ttla -coverage 1 Spec.tla",
  },
  {
    flag: "-lncheck",
    arg: "S",
    category: "compat",
    summary: "Accepted for TLC compatibility. No effect on the result.",
    example: "ttla -lncheck final Spec.tla",
  },
];

/**
 * The 13 exit codes of the usage text (`src/main.zig:250-252`), ascending.
 * Meanings follow what the binary does (`CheckStatus.exit_code` in
 * `src/types.zig`, `ConformKind.exit_code` in `src/conform.zig`,
 * `TraceStatus.exit_code` in `src/trace.zig`).
 */
export const EXIT_CODES: ReadonlyArray<ExitCodeEntry> = [
  {
    code: 0,
    name: "success",
    meaning: "The check finished and nothing was violated. Also `--help`, `-version`, a successful `pcal`, and a trace that conforms.",
  },
  {
    code: 1,
    name: "usage error",
    meaning: "The command line could not be parsed: unknown option, missing value, bad number, no spec, or two specs. Also `typecheck` when it finds a type error.",
  },
  {
    code: 10,
    name: "assumption",
    meaning: "An `ASSUME` in the spec is false for the configured constants.",
  },
  {
    code: 11,
    name: "deadlock",
    meaning: "A reachable state has no successor and deadlock checking is on.",
  },
  {
    code: 12,
    name: "safety",
    meaning:
      "An `INVARIANT` is violated. Also a `--prove` run that does not prove the invariant, and an invariant violated along a validated trace.",
  },
  {
    code: 13,
    name: "liveness",
    meaning: "A `PROPERTY` is violated, for example a liveness rule (one that says something eventually happens). Its trace is a lasso: a path to a cycle, then the cycle. Action properties such as `[][A]_v` also exit 13.",
  },
  {
    code: 14,
    name: "assertion",
    meaning: "An `Assert(...)` in the spec evaluated to `FALSE`. Not listed in the usage text.",
  },
  {
    code: 20,
    name: "conform/trace divergence",
    meaning: "`conform` or `--trace`: the recorded execution is not a behavior of the spec.",
  },
  {
    code: 21,
    name: "trace error",
    meaning: "`conform` or `--trace`: the trace file cannot be read or is not valid JSON Lines.",
  },
  {
    code: 22,
    name: "conform limit",
    meaning: "`conform`: more spec states are consistent with the trace than the limit allows (default 100,000).",
  },
  {
    code: 23,
    name: "coverage failed",
    meaning:
      "`--trace`: the trace matched, but a coverage gate failed (`--require-all-actions`, `--require-all-fields` or `--max-stutters`).",
  },
  {
    code: 24,
    name: "quality/mutation/suite gate failed",
    meaning: "`mutate`, `quality`, `suite`, `--vacuity`, or `--observation`: a spec quality or manifest gate failed.",
  },
  {
    code: 75,
    name: "evaluation error",
    meaning:
      "Evaluating the spec, `Init`, `Next`, a property or a constraint failed, or an error was raised inside a nested call (TLC error code 2100). Not listed in the usage text.",
  },
  {
    code: 76,
    name: "invariant evaluation error",
    meaning: "Evaluating an invariant directly failed, for example a type error inside `INVARIANT` (TLC error code 2111). Not listed in the usage text.",
  },
  {
    code: 77,
    name: "tautology",
    meaning: "A `PROPERTY` is a tautology, so it can never fail. Not listed in the usage text.",
  },
  {
    code: 150,
    name: "parse error",
    meaning: "The TLA+ module or a PlusCal algorithm failed to parse or resolve, or the module file was not found.",
  },
  {
    code: 151,
    name: "config error",
    meaning: "The `.cfg` file is missing, malformed, names an undefined operator, or leaves a `CONSTANT` unassigned.",
  },
  {
    code: 255,
    name: "runtime error",
    meaning: "Any other runtime error: an inconclusive `--prove`, a `conform` run whose module fails to load, or a checkpoint that could not be recovered. Evaluation errors in a check exit 75 or 76.",
  },
];

export const flagsInCategory = (category: CliFlagCategory): ReadonlyArray<CliFlagDef> =>
  CLI_FLAGS.filter((entry) => entry.category === category);

/** `-workers N|auto`, `-DTLA-Library=DIRS`, `-json`: the flag as it is typed. */
export const flagSignature = (entry: CliFlagDef): string => {
  if (entry.arg === undefined) return entry.flag;
  return entry.flag.endsWith("=") ? `${entry.flag}${entry.arg}` : `${entry.flag} ${entry.arg}`;
};
