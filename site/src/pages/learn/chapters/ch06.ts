/**
 * Chapter 6 — Liveness & Fairness (`FairScheduler`). Owned by P-03b.
 * Specs transcribed verbatim from refs/motion-and-curriculum-blueprint.md §4.
 * Module scope is DOM-free (the Edge Worker imports it via chapters/index.ts).
 */
import type { LearnChapterDef } from "../../../contracts.ts";
import { mountFairSchedulerToy } from "../toys/ch06-scheduler.ts";
import {
  BLANK,
  cfgHas,
  checkerProblem,
  defineSpec,
  definitionBody,
  specSource,
  stripTlaComments,
  type SpecRow,
} from "../toys/ch05to08-kit.ts";

const CFG = "SPECIFICATION Spec\nPROPERTY NoStarvation\n";

const before: ReadonlyArray<SpecRow> = [
  ["header", "---- MODULE FairScheduler ----", "Model: FairScheduler"],
  ["constant", 'Workers == {"alice", "bob"}', 'Defined: Workers is {"alice", "bob"}', { vars: ["Workers"] }],
  ["variables", "VARIABLES status, lock", "State tracked: status, lock", { vars: ["status", "lock"] }],
  ["constant", "vars == <<status, lock>>", "State tuple: vars = <<status, lock>>", { vars: ["vars"] }],
  BLANK,
  ["init", "Init ==", "Start state:", { action: "Init" }],
  [
    "init",
    '  /\\ status = [w \\in Workers |-> "idle"]',
    '  • status starts as "idle" for every worker w',
    { action: "Init", vars: ["status"] },
  ],
  ["init", '  /\\ lock = "free"', '  • lock starts as "free"', { action: "Init", vars: ["lock"] }],
  BLANK,
  ["action_header", "Want(w) ==", 'Step "Want(w)":', { action: "Want" }],
  ["guard", '  /\\ status[w] = "idle"', '  • only if status[w] is "idle"', { action: "Want", vars: ["status"] }],
  [
    "update",
    "  /\\ status' = [status EXCEPT ![w] = \"waiting\"]",
    '  • next status[w] = "waiting" (others stay same)',
    { action: "Want", vars: ["status"] },
  ],
  ["frame", "  /\\ UNCHANGED lock", "  • keep lock unchanged", { action: "Want", vars: ["lock"] }],
  BLANK,
  ["action_header", "Enter(w) ==", 'Step "Enter(w)":', { action: "Enter" }],
  ["guard", '  /\\ status[w] = "waiting"', '  • only if status[w] is "waiting"', { action: "Enter", vars: ["status"] }],
  ["guard", '  /\\ lock = "free"', '  • only if lock is "free"', { action: "Enter", vars: ["lock"] }],
  ["update", "  /\\ lock' = w", "  • next lock = w", { action: "Enter", vars: ["lock"] }],
  [
    "update",
    "  /\\ status' = [status EXCEPT ![w] = \"running\"]",
    '  • next status[w] = "running" (others stay same)',
    { action: "Enter", vars: ["status"] },
  ],
  BLANK,
  ["action_header", "Leave(w) ==", 'Step "Leave(w)":', { action: "Leave" }],
  ["guard", '  /\\ status[w] = "running"', '  • only if status[w] is "running"', { action: "Leave", vars: ["status"] }],
  ["update", '  /\\ lock\' = "free"', '  • next lock = "free"', { action: "Leave", vars: ["lock"] }],
  [
    "update",
    "  /\\ status' = [status EXCEPT ![w] = \"idle\"]",
    '  • next status[w] = "idle" (others stay same)',
    { action: "Leave", vars: ["status"] },
  ],
  BLANK,
  [
    "next",
    "Next == \\E w \\in Workers : Want(w) \\/ Enter(w) \\/ Leave(w)",
    "Allowed steps: pick any worker w, run Want, Enter, or Leave",
  ],
  BLANK,
];

const starterSpecLine: SpecRow = [
  "spec",
  "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)",
  "Run rule: Start, repeat Next (or idle), weakly fair overall",
  { action: "Spec", vars: ["vars"] },
];

const fixedSpecLine: SpecRow = [
  "spec",
  "Spec == Init /\\ [][Next]_vars /\\ (\\A w \\in Workers : SF_vars(Enter(w)) /\\ WF_vars(Leave(w)))",
  "Run rule: Start, repeat Next (or idle), strongly fair Enter(w) + weakly fair Leave(w)",
  { action: "Spec", vars: ["vars"] },
];

const after: ReadonlyArray<SpecRow> = [
  BLANK,
  ["property", "NoStarvation ==", 'Progress rule "NoStarvation":', { rule: "NoStarvation" }],
  [
    "property",
    '  \\A w \\in Workers : status[w] = "waiting" ~> status[w] = "running"',
    "  for every worker w: waiting always leads to running eventually",
    { rule: "NoStarvation", vars: ["status"] },
  ],
  ["footer", "====", "End of model"],
];

export const FAIR_STARTER_SPEC = defineSpec(
  {
    id: "ch06-fair-scheduler-starter",
    moduleName: "FairScheduler",
    title: "Fair Scheduler (weak fairness on Next)",
    summary: "WF_vars(Next) only promises that something keeps happening, so Bob can loop forever while Alice waits.",
    cfg: CFG,
    checkOptions: { deadlock: false },
  },
  [...before, starterSpecLine, ...after],
);

export const FAIR_FIXED_SPEC = defineSpec(
  {
    id: "ch06-fair-scheduler-fixed",
    moduleName: "FairScheduler",
    title: "Fair Scheduler (strong fairness on Enter)",
    summary: "SF_vars(Enter(w)) forces any worker that is repeatedly able to enter to eventually run.",
    cfg: CFG,
    checkOptions: { deadlock: false },
  },
  [...before, fixedSpecLine, ...after],
);

export const CHAPTER_06: LearnChapterDef = {
  index: 6,
  slug: "06-liveness",
  title: "Liveness & Fairness",
  subtitle: "Nothing bad ever happens is not enough. Something good must eventually happen, too.",
  estimatedMinutes: 18,
  toyName: "Starving Worker & Fair Scheduler",
  prerequisites: ["01-states", "02-nondeterminism", "03-invariants", "04-sets-functions", "05-deadlock"],
  conceptsIntroduced: [
    "vars == <<...>>",
    "[][Next]_vars (stuttering)",
    "WF_vars (weak fairness)",
    "SF_vars (strong fairness)",
    "<> (eventually)",
    "[] (always)",
    "[]<> (infinitely often)",
    "~> (leads to)",
    "SPECIFICATION / PROPERTY in .cfg",
    "Lasso counterexamples (exit code 13)",
  ],
  directAnswerLead:
    "Liveness properties say something good eventually happens, like every waiting worker eventually running. They are written with temporal operators such as ~> (leads to) and checked as a PROPERTY. A violation is an infinite behaviour, so tiger-tla reports it as a lasso: a path into a loop that repeats forever, with exit code 13. Fairness assumptions (WF_vars, SF_vars) rule out lazy or adversarial schedules.",
  narrativeSections: [
    {
      heading: "Safety is not the whole story",
      paragraphs: [
        "Invariants (Chapter 3) and deadlock checking (Chapter 5) both look at single states: is this state bad, and can this state move? Neither notices a system that keeps moving but never gets anywhere useful. Alice can ask for the CPU while Bob takes it, gives it back, takes it again, forever. No state is wrong and nothing is stuck, yet Alice never runs.",
        "A liveness property talks about whole behaviours instead of single states. NoStarvation says: for every worker w, status[w] = \"waiting\" ~> status[w] = \"running\". The ~> arrow reads \"leads to\": whenever the left side holds, the right side must hold at some later point.",
      ],
    },
    {
      heading: "The temporal vocabulary",
      paragraphs: [
        "[]P means P holds in every state of the behaviour (always). <>P means P holds in some state from now on (eventually). Combine them: []<>P means P happens infinitely often, and P ~> Q is shorthand for [](P => <>Q).",
        "The model also gets a name for its whole state, vars == <<status, lock>>, and a single formula describing every allowed behaviour: Spec == Init /\\ [][Next]_vars /\\ ... . The [Next]_vars part allows each step to be either a Next step or a stutter, a step where vars does not change at all. Stuttering is why a plain spec never promises progress: a behaviour that stutters forever after Init is allowed.",
      ],
      callout: {
        kind: "note",
        text: "Liveness specs are checked with SPECIFICATION Spec and PROPERTY NoStarvation in the .cfg, instead of INIT/NEXT and INVARIANT.",
      },
    },
    {
      heading: "Fairness: ruling out lazy schedulers",
      paragraphs: [
        "Fairness conditions remove behaviours where the scheduler is unreasonable. Weak fairness WF_vars(A) says: if A stays enabled continuously, it must eventually happen. Strong fairness SF_vars(A) says: if A is enabled again and again, even with gaps, it must eventually happen.",
        "The starter spec only asks for WF_vars(Next). That forbids stuttering forever, but any step of Next satisfies it, including Bob's. So the checker finds a lasso: Alice becomes \"waiting\", then Bob loops Want -> Enter -> Leave and the trace says Back to state K. NoStarvation is violated, exit code 13.",
      ],
      callout: {
        kind: "pitfall",
        text: "Even WF_vars(Enter(w)) still starves Alice: every time Bob holds the lock, Enter(\"alice\") is disabled, so it is never continuously enabled and weak fairness never kicks in.",
      },
    },
    {
      heading: "Strong fairness closes the loop",
      paragraphs: [
        "Enter(\"alice\") is enabled each time Bob leaves and the lock is free, then disabled again when Bob re-enters. That is exactly the \"enabled infinitely often\" pattern strong fairness talks about. Replacing the fairness clause with \\A w \\in Workers : SF_vars(Enter(w)) /\\ WF_vars(Leave(w)) forbids the starvation loop, and WF_vars(Leave(w)) makes sure a running worker eventually gives the lock back.",
        "Run the toy's adversary loop on both specs: with weak fairness the loop runs forever and the lasso ring keeps spinning; with strong fairness the gate forces Alice in.",
      ],
    },
  ],
  prediction: {
    prompt:
      "With WF_vars(Next) only, Bob keeps entering and leaving while Alice waits. Why doesn't WF_vars(Next) forbid that infinite loop?",
    options: [
      {
        id: "a",
        label: "WF_vars(Next) only demands that some step of Next happens, and Bob's steps satisfy it while Alice starves.",
        correct: true,
        explanation:
          "Right. Weak fairness on the whole Next action only rules out stopping. Which worker moves is still up to the scheduler, so a Bob-only loop is a fair behaviour of this spec.",
      },
      {
        id: "b",
        label: "WF_vars(Next) is a syntax error for parameterized actions.",
        correct: false,
        explanation:
          "It is valid TLA+ and tiger-tla checks it. It is just too weak: the checker returns a NoStarvation lasso, not a parse error.",
      },
      {
        id: "c",
        label: "The checker only explores finite traces, so it cannot see an infinite loop.",
        correct: false,
        explanation:
          "The state space is finite, so every infinite behaviour ends up repeating states. tiger-tla reports exactly that repeating cycle as a lasso counterexample with exit code 13.",
      },
    ],
  },
  starterSpec: FAIR_STARTER_SPEC,
  fixedSpec: FAIR_FIXED_SPEC,
  challenge: {
    goal: "Replace WF_vars(Next) on line 28 so every waiting worker eventually runs: strong fairness on Enter(w) and weak fairness on Leave(w) for every worker.",
    hint: "Spec == Init /\\ [][Next]_vars /\\ (\\A w \\in Workers : SF_vars(Enter(w)) /\\ WF_vars(Leave(w)))",
    solutionTla: specSource(FAIR_FIXED_SPEC),
    solutionCfg: CFG,
    verify: (res, tla, cfg) => {
      const problem = checkerProblem(res);
      if (problem !== null) return { passed: false, feedback: problem };
      if (res.status === "property") {
        return {
          passed: false,
          feedback: `Starvation lasso found (${res.violated_name ?? "NoStarvation"} violated, exit 13). Use SF_vars(Enter(w)) and WF_vars(Leave(w)) for every worker.`,
        };
      }
      const src = stripTlaComments(tla);
      if (!cfgHas(cfg, "PROPERTY", "NoStarvation")) {
        return { passed: false, feedback: "The .cfg must still check PROPERTY NoStarvation." };
      }
      const property = definitionBody(src, "NoStarvation") ?? "";
      if (!/"waiting"[^~]*~>[^~]*"running"/.test(property)) {
        return {
          passed: false,
          feedback: 'Keep NoStarvation as written: status[w] = "waiting" ~> status[w] = "running" for every worker.',
        };
      }
      if (!/\bSF_vars\s*\(\s*Enter\s*\(/.test(definitionBody(src, "Spec") ?? "")) {
        return { passed: false, feedback: "Put strong fairness on Enter itself: SF_vars(Enter(w)) inside Spec." };
      }
      if (res.status !== "ok" || res.exit_code !== 0) {
        return { passed: false, feedback: `Checker returned ${res.status} (exit ${res.exit_code}).` };
      }
      const passed = (res.distinct ?? 0) >= 8;
      return {
        passed,
        feedback: passed
          ? "Liveness proved! Strong fairness on Enter(w) rules out every starvation lasso."
          : `The model only reaches ${res.distinct ?? 0} states; keep Init and Next as they were and change only the Spec fairness.`,
      };
    },
  },
  relatedPresetIds: ["starvation", "starvation-fixed", "starved-elevator"],
  cliBridgeCommand: "ttla -workers auto --diff-trace FairScheduler.tla",
  mountToy: (host, ctx) => mountFairSchedulerToy(host, ctx),
};
