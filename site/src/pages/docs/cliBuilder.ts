/**
 * Pure model of the interactive CLI command builder.
 *
 * The option table mirrors the real argument parser in `src/main.zig`
 * (`parse_args`, `apply_flag`, `takes_value`, `run_pcal_cli`,
 * `run_conform_cli`, `run_lsp_cli`) so the builder can only assemble command
 * lines that parse:
 *   - `--prove` wins over `--trace`, which wins over the regular checker
 *     (`main.zig` dispatch), so the five run modes are mutually exclusive and
 *     each mode only offers the options that mode actually reads.
 *   - `-simulate` swallows the next token as PARAMS when it contains `=` or is
 *     `stats` (`is_sim_param_token`), so the mode flag is emitted first and a
 *     spec path that would be swallowed is rejected.
 *   - values are validated with the same rules the CLI applies (`-workers`
 *     `auto|1..1024`, `-fpmem N|F`, `--tier` choices, positive integers, ...).
 *     An invalid value is reported and left out of the command.
 *   - `-fpmem` only does anything with `-store`; `-fair` / `-noFair` are a
 *     single choice.
 * Human summaries come from CLI_FLAGS (P-04a) when it documents the flag;
 * the fallback strings are the usage text in `src/main.zig`.
 */
import type { CliFlagDef, ExitCodeEntry } from "../../contracts.ts";

export type Subcommand = "check" | "pcal" | "conform" | "lsp";
export type CheckMode = "bfs" | "simulate" | "symbolic" | "prove" | "trace";

export const SUBCOMMANDS: ReadonlyArray<{ readonly id: Subcommand; readonly label: string; readonly usage: string; readonly blurb: string }> = [
  { id: "check", label: "check", usage: "ttla [options] SPEC[.tla]", blurb: "Model-check a spec (TLC-compatible command line)." },
  { id: "pcal", label: "pcal", usage: "ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]", blurb: "Translate a PlusCal algorithm into TLA+." },
  { id: "conform", label: "conform", usage: "ttla conform [options] SPEC[.tla] TRACE", blurb: "Check that a recorded execution trace is a behaviour of the spec." },
  { id: "lsp", label: "lsp", usage: "ttla lsp", blurb: "Start the TLA+/PlusCal LSP 3.17 server on stdio." },
];

export const CHECK_MODES: ReadonlyArray<{ readonly id: CheckMode; readonly label: string; readonly flag: string | null; readonly blurb: string }> = [
  { id: "bfs", label: "Exhaustive", flag: null, blurb: "Breadth-first search of every reachable state (the default)." },
  { id: "simulate", label: "Simulate", flag: "-simulate", blurb: "Random simulation: sample behaviours instead of exploring all of them." },
  { id: "symbolic", label: "Symbolic", flag: "--symbolic", blurb: "Opt-in symbolic BMC + k-induction backend (QF_LIA + Booleans)." },
  { id: "prove", label: "Prove", flag: "--prove", blurb: "Explicit inductive invariant prover (Init => Inv, Inv /\\ Next => Inv')." },
  { id: "trace", label: "Trace", flag: "--trace", blurb: "Validate an NDJSON execution trace against the spec." },
];

export type OptionKind = "toggle" | "value" | "choice";

export interface BuilderOption {
  /** Unique key in builder state. */
  readonly key: string;
  readonly flag: string;
  readonly sub: Subcommand;
  /** Check modes that read this option (check subcommand only). */
  readonly modes?: ReadonlyArray<CheckMode>;
  readonly kind: OptionKind;
  readonly argLabel?: string;
  readonly defaultValue?: string;
  readonly choices?: ReadonlyArray<string>;
  /** `-DTLA-Library=DIRS` is a single token. */
  readonly attached?: boolean;
  /** Key of another option that must be on for this one to apply. */
  readonly requires?: string;
  /** Keys of options this one replaces when switched on. */
  readonly excludes?: ReadonlyArray<string>;
  readonly group: "Search" | "Output" | "Storage" | "Mode" | "Inputs" | "Translation" | "Coverage";
  readonly fallbackSummary: string;
  readonly validate?: (value: string) => string | null;
}

// ---------------------------------------------------------------------------
// Validators (same rules as main.zig)
// ---------------------------------------------------------------------------

export const WORKERS_MAX = 1024;
const FPMEM_MIB_MAX = 1024 * 1024;

const positiveInt = (value: string): string | null =>
  /^\d+$/.test(value) && Number(value) >= 1 ? null : "Expected a positive integer.";

const nonNegativeInt = (value: string): string | null => (/^\d+$/.test(value) ? null : "Expected a whole number.");

const signedInt = (value: string): string | null => (/^-?\d+$/.test(value) ? null : "Expected an integer.");

/** `--triage-depth` / `--max-hidden-steps`: `parseUnsigned` then `> 1024` is `error.BadNumber` (main.zig `apply_ext_valued`). */
export const DEPTH_MAX = 1024;
export const validateDepth = (value: string): string | null => {
  if (!/^\d+$/.test(value)) return `Expected a whole number 0..${DEPTH_MAX}.`;
  return Number(value) <= DEPTH_MAX ? null : `At most ${DEPTH_MAX}.`;
};

const nonEmptyPath = (value: string): string | null => (value.trim() === "" ? "Path required." : null);

export const validateWorkers = (value: string): string | null => {
  if (value === "auto") return null;
  if (!/^\d+$/.test(value)) return "Use `auto` or a number of threads.";
  const n = Number(value);
  if (n === 0) return "At least one worker is required.";
  if (n > WORKERS_MAX) return `At most ${WORKERS_MAX} workers.`;
  return null;
};

export const validateFpmem = (value: string): string | null => {
  if (/^\d+$/.test(value)) {
    const n = Number(value);
    return n >= 1 && n <= FPMEM_MIB_MAX ? null : `MiB must be 1..${FPMEM_MIB_MAX}.`;
  }
  const f = Number(value);
  if (value.trim() === "" || !Number.isFinite(f) || f <= 0) return "Use MiB (e.g. 4096) or a fraction 0<F<1.";
  if (f > FPMEM_MIB_MAX) return `MiB must be 1..${FPMEM_MIB_MAX}.`;
  return null;
};

/** `-simulate` PARAMS: comma list of `num=N`, `file=PREFIX`, `stats`, `stats=none|basic|full`. */
export const validateSimParams = (value: string): string | null => {
  if (value.trim() === "") return null;
  if (value.startsWith("-")) return "PARAMS cannot start with `-`.";
  if (!value.includes("=") && value !== "stats") return "Use num=N, file=PREFIX or stats=basic.";
  for (const part of value.split(",")) {
    if (part === "") continue;
    if (part.startsWith("num=")) {
      if (!/^\d+$/.test(part.slice(4))) return "`num=` needs a whole number.";
    } else if (part.startsWith("file=")) {
      if (part.length === 5) return "`file=` needs a prefix.";
    } else if (part === "stats") {
      continue;
    } else if (part.startsWith("stats=")) {
      if (!["none", "basic", "full"].includes(part.slice(6))) return "`stats=` is none, basic or full.";
    } else return `Unknown simulate parameter \`${part}\`.`;
  }
  return null;
};

// ---------------------------------------------------------------------------
// Option table
// ---------------------------------------------------------------------------

const ALL_CHECK: ReadonlyArray<CheckMode> = ["bfs", "simulate", "symbolic", "prove", "trace"];
const CHECKERS: ReadonlyArray<CheckMode> = ["bfs", "simulate", "symbolic"];

export const BUILDER_OPTIONS: ReadonlyArray<BuilderOption> = [
  // --- check: inputs ---
  { key: "config", flag: "-config", sub: "check", modes: ALL_CHECK, kind: "value", argLabel: "FILE", defaultValue: "Spec.cfg", group: "Inputs", fallbackSummary: "configuration file (default: SPEC.cfg)", validate: nonEmptyPath },
  { key: "library", flag: "-DTLA-Library=", sub: "check", modes: ALL_CHECK, kind: "value", argLabel: "DIRS", defaultValue: "modules", attached: true, group: "Inputs", fallbackSummary: "additional EXTENDS/INSTANCE module search directories", validate: nonEmptyPath },
  // --- check: search ---
  { key: "workers", flag: "-workers", sub: "check", modes: ["bfs", "simulate", "prove"], kind: "value", argLabel: "N|auto", defaultValue: "auto", group: "Search", fallbackSummary: "number of worker threads (auto: one per core)", validate: validateWorkers },
  { key: "deadlock", flag: "-deadlock", sub: "check", modes: CHECKERS, kind: "toggle", group: "Search", fallbackSummary: "do not check for deadlock" },
  { key: "tier", flag: "--tier", sub: "check", modes: ["bfs"], kind: "choice", argLabel: "auto|general|bitpack|compare", defaultValue: "auto", choices: ["auto", "general", "bitpack", "compare"], group: "Search", fallbackSummary: "state-storage tier (default: auto)" },
  { key: "por", flag: "--por", sub: "check", modes: ["bfs"], kind: "toggle", group: "Search", fallbackSummary: "opt-in Mode B certified safety+deadlock partial-order reduction" },
  { key: "autoSymmetry", flag: "--auto-symmetry", sub: "check", modes: ["bfs"], kind: "toggle", group: "Search", fallbackSummary: "opt-in certified automatic symmetry reduction (safety mode)" },
  { key: "exactKeys", flag: "--exact-keys", sub: "check", modes: ["bfs"], kind: "toggle", group: "Search", fallbackSummary: "verify full state equality on fingerprint hits" },
  { key: "cache", flag: "--cache", sub: "check", modes: ["bfs"], kind: "toggle", group: "Search", fallbackSummary: "opt-in two-stage BLAKE3 verification cache" },
  // --- check: storage ---
  { key: "store", flag: "-store", sub: "check", modes: ["bfs"], kind: "value", argLabel: "DIR", defaultValue: "states", group: "Storage", fallbackSummary: "spill BFS frontier to checksummed 64 KiB chunks in DIR", validate: nonEmptyPath },
  { key: "fpmem", flag: "-fpmem", sub: "check", modes: ["bfs"], kind: "value", argLabel: "N|F", defaultValue: "4096", requires: "store", group: "Storage", fallbackSummary: "fingerprint RAM cap in MiB (or 0<F<1 fraction) with -store", validate: validateFpmem },
  // --- check: output ---
  { key: "json", flag: "-json", sub: "check", modes: ALL_CHECK, kind: "toggle", group: "Output", fallbackSummary: "print a single JSON result object instead of TLC output" },
  { key: "diffTrace", flag: "--diff-trace", sub: "check", modes: ["bfs", "simulate", "symbolic", "prove"], kind: "toggle", group: "Output", fallbackSummary: "show only changed variables on counterexample steps 2+" },
  // --- check: mode-specific ---
  { key: "simDepth", flag: "-depth", sub: "check", modes: ["simulate"], kind: "value", argLabel: "N", defaultValue: "100", group: "Mode", fallbackSummary: "maximum trace depth for -simulate (default: 100)", validate: positiveInt },
  { key: "simSeed", flag: "-seed", sub: "check", modes: ["simulate"], kind: "value", argLabel: "N", defaultValue: "42", group: "Mode", fallbackSummary: "PRNG seed for -simulate", validate: signedInt },
  { key: "symbolicDepth", flag: "--symbolic-depth", sub: "check", modes: ["symbolic"], kind: "value", argLabel: "N", defaultValue: "32", group: "Mode", fallbackSummary: "max BMC / k-induction unrolling depth (default: 32)", validate: positiveInt },
  { key: "triageDepth", flag: "--triage-depth", sub: "check", modes: ["prove"], kind: "value", argLabel: "N", defaultValue: "8", group: "Mode", fallbackSummary: "bounded CTI reachability triage depth for --prove (default: 8)", validate: validateDepth },
  { key: "maxHidden", flag: "--max-hidden-steps", sub: "check", modes: ["trace"], kind: "value", argLabel: "N", defaultValue: "4", group: "Coverage", fallbackSummary: "allow up to N hidden BFS steps between trace observations", validate: validateDepth },
  { key: "requireActions", flag: "--require-all-actions", sub: "check", modes: ["trace"], kind: "toggle", group: "Coverage", fallbackSummary: "fail trace coverage if any spec Next disjunct is uncovered" },
  { key: "requireFields", flag: "--require-all-fields", sub: "check", modes: ["trace"], kind: "toggle", group: "Coverage", fallbackSummary: "fail trace if any observed state misses a spec variable" },
  { key: "maxStutters", flag: "--max-stutters", sub: "check", modes: ["trace"], kind: "value", argLabel: "N", defaultValue: "0", group: "Coverage", fallbackSummary: "fail trace coverage if stuttering steps exceed N", validate: nonNegativeInt },
  // --- pcal ---
  { key: "pcalNocfg", flag: "-nocfg", sub: "pcal", kind: "toggle", group: "Translation", fallbackSummary: "do not generate a .cfg configuration next to the translation" },
  { key: "pcalFair", flag: "-fair", sub: "pcal", kind: "toggle", excludes: ["pcalNoFair"], group: "Translation", fallbackSummary: "add weak fairness for Next, as with a fair algorithm" },
  { key: "pcalNoFair", flag: "-noFair", sub: "pcal", kind: "toggle", excludes: ["pcalFair"], group: "Translation", fallbackSummary: "suppress generated fairness, including process and label annotations" },
  { key: "pcalStdout", flag: "-stdout", sub: "pcal", kind: "toggle", group: "Output", fallbackSummary: "print the translation to stdout instead of writing FILE (and its .cfg)" },
  // --- conform ---
  { key: "conformConfig", flag: "-config", sub: "conform", kind: "value", argLabel: "FILE", defaultValue: "Spec.cfg", group: "Inputs", fallbackSummary: "configuration file (default: SPEC.cfg)", validate: nonEmptyPath },
  { key: "conformLimit", flag: "-limit", sub: "conform", kind: "value", argLabel: "N", defaultValue: "100000", group: "Search", fallbackSummary: "maximum number of spec states tracked for one observation (default: 100000)", validate: positiveInt },
  { key: "conformStrict", flag: "-strict", sub: "conform", kind: "toggle", group: "Search", fallbackSummary: "every observation must give every variable" },
  { key: "conformStutter", flag: "-stutter", sub: "conform", kind: "toggle", group: "Search", fallbackSummary: "an observation without an action may also be matched by no step at all" },
  { key: "conformNoConstraints", flag: "-noconstraints", sub: "conform", kind: "toggle", group: "Search", fallbackSummary: "do not apply the CONSTRAINT / ACTION_CONSTRAINT bounds of the configuration" },
  { key: "conformJson", flag: "-json", sub: "conform", kind: "toggle", group: "Output", fallbackSummary: "print a single JSON result object" },
];

export const optionByKey = (key: string): BuilderOption | undefined => BUILDER_OPTIONS.find((option) => option.key === key);

// ---------------------------------------------------------------------------
// State + assembly
// ---------------------------------------------------------------------------

export interface BuilderState {
  readonly sub: Subcommand;
  readonly mode: CheckMode;
  readonly spec: string;
  readonly trace: string;
  readonly simParams: string;
  /** Keys of options switched on. */
  readonly on: ReadonlyArray<string>;
  /** Current text of value/choice options (absent = defaultValue). */
  readonly values: Readonly<Record<string, string>>;
}

export const INITIAL_BUILDER: BuilderState = {
  sub: "check",
  mode: "bfs",
  spec: "Spec.tla",
  trace: "trace.ndjson",
  simParams: "num=10",
  on: ["workers", "diffTrace"],
  values: {},
};

export const optionApplies = (option: BuilderOption, state: Pick<BuilderState, "sub" | "mode">): boolean =>
  option.sub === state.sub && (option.sub !== "check" || option.modes === undefined || option.modes.includes(state.mode));

export const valueOf = (state: BuilderState, option: BuilderOption): string =>
  state.values[option.key] ?? option.defaultValue ?? "";

/** Toggles an option, honouring `excludes` (e.g. `-fair` vs `-noFair`). */
export const toggleOption = (state: BuilderState, key: string): BuilderState => {
  const option = optionByKey(key);
  if (option === undefined) return state;
  if (state.on.includes(key)) return { ...state, on: state.on.filter((entry) => entry !== key) };
  const excluded = new Set(option.excludes ?? []);
  return { ...state, on: [...state.on.filter((entry) => !excluded.has(entry)), key] };
};

export const setOptionValue = (state: BuilderState, key: string, value: string): BuilderState => ({
  ...state,
  values: { ...state.values, [key]: value },
});

/** POSIX-shell quoting: bare when safe, otherwise single quotes. */
export const shellQuote = (value: string): string =>
  /^[A-Za-z0-9_@%+=:,./-]+$/.test(value) ? value : `'${value.replace(/'/g, `'\\''`)}'`;

export interface BuilderIssue {
  readonly key: string;
  readonly message: string;
}

export interface ActiveFlag {
  readonly key: string;
  readonly flag: string;
  readonly display: string;
  readonly summary: string;
}

export interface BuiltCommand {
  readonly argv: ReadonlyArray<string>;
  readonly text: string;
  readonly active: ReadonlyArray<ActiveFlag>;
  readonly issues: ReadonlyArray<BuilderIssue>;
  /** Non-blocking notes: the command parses, but a flag will not do what it says. */
  readonly hints: ReadonlyArray<BuilderIssue>;
  /** Exit codes this command line can produce. */
  readonly exitCodes: ReadonlyArray<number>;
}

const normalizeFlag = (flag: string): string => flag.trim().split(/[\s=]/)[0]?.toLowerCase() ?? "";

/** Summary from CLI_FLAGS (P-04a) when it documents the flag, else the main.zig usage text. */
export const summaryFor = (flag: string, fallback: string, flags: ReadonlyArray<CliFlagDef>): string => {
  const needle = normalizeFlag(flag);
  const match = flags.find((entry) => normalizeFlag(entry.flag) === needle);
  return match?.summary ?? fallback;
};

const CHECK_EXIT_CODES = [0, 1, 10, 11, 12, 13, 150, 151, 255];
/** `execute_conform`: 0, usage 1, the checker's 10/12/13, conform's 20/21/22 (conform.zig), setup errors 255. */
const CONFORM_EXIT_CODES = [0, 1, 10, 12, 13, 20, 21, 22, 255];
/** `prove_exit_code`: proved 0, CTI 12, unknown / setup error 255 (+ usage 1). */
const PROVE_EXIT_CODES = [0, 1, 12, 255];
/** trace.zig `exit_*`: ok, invariant 12, diverged 20, parse 21, coverage 23, spec 150, cfg 151, runtime 255. */
const TRACE_EXIT_CODES = [0, 1, 12, 20, 21, 23, 150, 151, 255];

/** Exit codes a command line can produce (DESIGN_SPEC §1.6 + main.zig dispatch). */
export const exitCodesFor = (state: BuilderState): ReadonlyArray<number> => {
  switch (state.sub) {
    case "lsp":
      return [0, 1];
    case "pcal":
      return [0, 1, 150];
    case "conform":
      return CONFORM_EXIT_CODES;
    case "check": {
      if (state.mode === "prove") return PROVE_EXIT_CODES;
      if (state.mode === "trace") {
        const coverage = state.on.includes("requireActions") || state.on.includes("requireFields") || state.on.includes("maxStutters");
        return coverage ? TRACE_EXIT_CODES : TRACE_EXIT_CODES.filter((code) => code !== 23);
      }
      const deadlockOff = state.on.includes("deadlock");
      return CHECK_EXIT_CODES.filter((code) => !(deadlockOff && code === 11));
    }
  }
};

export const buildCommand = (state: BuilderState, flags: ReadonlyArray<CliFlagDef> = []): BuiltCommand => {
  const argv: string[] = ["ttla"];
  const active: ActiveFlag[] = [];
  const issues: BuilderIssue[] = [];
  const hints: BuilderIssue[] = [];

  if (state.sub !== "check") argv.push(state.sub);

  if (state.sub === "check") {
    const mode = CHECK_MODES.find((entry) => entry.id === state.mode);
    if (mode !== undefined && mode.flag !== null) {
      if (state.mode === "simulate") {
        argv.push("-simulate");
        const params = state.simParams.trim();
        const problem = validateSimParams(params);
        if (problem !== null) issues.push({ key: "simParams", message: problem });
        else if (params !== "") argv.push(shellQuote(params));
        active.push({ key: "mode", flag: "-simulate", display: params === "" || problem !== null ? "-simulate" : `-simulate ${params}`, summary: summaryFor("-simulate", "random simulation (num=N,file=PREFIX,stats=basic)", flags) });
      } else if (state.mode === "trace") {
        const trace = state.trace.trim();
        if (trace === "") issues.push({ key: "trace", message: "Trace file (or `-` for stdin) required." });
        else {
          argv.push("--trace", shellQuote(trace));
          active.push({ key: "mode", flag: "--trace", display: `--trace ${trace}`, summary: summaryFor("--trace", "validate an NDJSON execution trace against SPEC (or stdin with -)", flags) });
        }
      } else {
        argv.push(mode.flag);
        active.push({ key: "mode", flag: mode.flag, display: mode.flag, summary: summaryFor(mode.flag, mode.blurb, flags) });
      }
    }
  }

  for (const option of BUILDER_OPTIONS) {
    if (!optionApplies(option, state) || !state.on.includes(option.key)) continue;
    if (option.requires !== undefined && !state.on.includes(option.requires)) {
      const needed = optionByKey(option.requires);
      issues.push({ key: option.key, message: `${option.flag} only applies with ${needed?.flag ?? option.requires}.` });
      continue;
    }
    const summary = summaryFor(option.flag, option.fallbackSummary, flags);
    if (option.kind === "toggle") {
      argv.push(option.flag);
      active.push({ key: option.key, flag: option.flag, display: option.flag, summary });
      continue;
    }
    const value = valueOf(state, option).trim();
    const problem =
      option.kind === "choice"
        ? option.choices?.includes(value) === true
          ? null
          : `Expected one of ${option.choices?.join(", ") ?? ""}.`
        : (option.validate?.(value) ?? (value === "" ? "Value required." : null));
    if (problem !== null) {
      issues.push({ key: option.key, message: problem });
      continue;
    }
    if (option.attached === true) {
      argv.push(shellQuote(`${option.flag}${value}`));
      active.push({ key: option.key, flag: option.flag, display: `${option.flag}${value}`, summary });
    } else {
      argv.push(option.flag, shellQuote(value));
      active.push({ key: option.key, flag: option.flag, display: `${option.flag} ${value}`, summary });
    }
  }

  // positional arguments
  if (state.sub !== "lsp") {
    const spec = state.spec.trim();
    if (spec === "") issues.push({ key: "spec", message: state.sub === "pcal" ? "Input FILE required." : "SPEC file required." });
    else if (spec.startsWith("-")) issues.push({ key: "spec", message: "A path starting with `-` is parsed as an option." });
    else if (
      state.sub === "check" &&
      state.mode === "simulate" &&
      state.simParams.trim() === "" &&
      argv[argv.length - 1] === "-simulate" &&
      (spec.includes("=") || spec === "stats")
    ) {
      issues.push({ key: "spec", message: "-simulate would read this path as PARAMS; rename it or add PARAMS." });
    } else argv.push(shellQuote(spec));
  }
  if (state.sub === "conform") {
    const trace = state.trace.trim();
    if (trace === "") issues.push({ key: "trace", message: "TRACE file required." });
    else if (trace.startsWith("-")) issues.push({ key: "trace", message: "A path starting with `-` is parsed as an option." });
    else argv.push(shellQuote(trace));
  }

  // auto_symmetry.zig: `if (opts.por) return "POR active"` -> unreduced fallback.
  const isOn = (key: string): boolean => {
    const option = optionByKey(key);
    return option !== undefined && optionApplies(option, state) && state.on.includes(key);
  };
  if (isOn("por") && isOn("autoSymmetry")) {
    hints.push({ key: "autoSymmetry", message: "`--por` takes precedence: with both on, `--auto-symmetry` falls back to an unreduced run." });
  }

  return { argv, text: argv.join(" "), active, issues, hints, exitCodes: exitCodesFor(state) };
};

/** Exit-code table filter: numbers match by prefix, words match name/meaning. */
export const filterExitCodes = (codes: ReadonlyArray<ExitCodeEntry>, query: string): ReadonlyArray<ExitCodeEntry> => {
  const needle = query.trim().toLowerCase();
  if (needle === "") return codes;
  if (/^\d+$/.test(needle)) return codes.filter((entry) => String(entry.code).startsWith(needle));
  const tokens = needle.split(/\s+/);
  return codes.filter((entry) => {
    const hay = `${entry.code} ${entry.name} ${entry.meaning}`.toLowerCase();
    return tokens.every((token) => hay.includes(token));
  });
};
