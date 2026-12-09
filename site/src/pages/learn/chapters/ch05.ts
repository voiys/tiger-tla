/**
 * Chapter 5 — Deadlock & Concurrency Bugs (`DiningEngineers`). Owned by P-03b.
 * Specs transcribed verbatim from refs/motion-and-curriculum-blueprint.md §4.
 * Module scope is DOM-free (the Edge Worker imports it via chapters/index.ts).
 */
import type { LearnChapterDef } from "../../../contracts.ts";
import { mountDiningEngineersToy } from "../toys/ch05-dining.ts";
import {
  BLANK,
  checkerProblem,
  defineSpec,
  definitionBody,
  specSource,
  squash,
  stripTlaComments,
  type SpecRow,
} from "../toys/ch05to08-kit.ts";

const CFG = "INIT Init\nNEXT Next\n";

const head: ReadonlyArray<SpecRow> = [
  ["header", "---- MODULE DiningEngineers ----", "Model: DiningEngineers"],
  ["extends", "EXTENDS Naturals", "Uses: natural numbers 0, 1, 2, ... (Naturals)"],
  [
    "comment",
    "\\* Three engineers share three debug probes arranged in a circle.",
    "// Three engineers share three debug probes arranged in a circle.",
  ],
  ["constant", "Seats == 0..2", "Defined: Seats is the set {0, 1, 2}", { vars: ["Seats"] }],
  ["constant", "Free == 3", "Defined: Free is 3 (sentinel for an unowned probe)", { vars: ["Free"] }],
];

const starterOrdering: ReadonlyArray<SpecRow> = [
  ["constant", "First(s) == s", "Defined: engineer s grabs probe First(s) = s first", { vars: ["First"] }],
  [
    "constant",
    "Second(s) == (s + 1) % 3",
    "Defined: engineer s grabs probe Second(s) = (s + 1) mod 3 second",
    { vars: ["Second"] },
  ],
];

const fixedOrdering: ReadonlyArray<SpecRow> = [
  [
    "constant",
    "First(s) == IF s < (s + 1) % 3 THEN s ELSE (s + 1) % 3",
    "Defined: engineer s grabs lower-ID neighbor probe First(s) first",
    { vars: ["First"] },
  ],
  [
    "constant",
    "Second(s) == IF s < (s + 1) % 3 THEN (s + 1) % 3 ELSE s",
    "Defined: engineer s grabs higher-ID neighbor probe Second(s) second",
    { vars: ["Second"] },
  ],
];

const body: ReadonlyArray<SpecRow> = [
  BLANK,
  ["variables", "VARIABLES state, probe", "State tracked: state, probe", { vars: ["state", "probe"] }],
  BLANK,
  ["init", "Init ==", "Start state:", { action: "Init" }],
  [
    "init",
    '  /\\ state = [s \\in Seats |-> "coding"]',
    '  • state starts as "coding" for every engineer s',
    { action: "Init", vars: ["state"] },
  ],
  ["init", "  /\\ probe = [p \\in Seats |-> Free]", "  • every probe p starts as Free", { action: "Init", vars: ["probe"] }],
  BLANK,
  ["action_header", "TakeFirst(s) ==", 'Step "TakeFirst(s)":', { action: "TakeFirst" }],
  ["guard", '  /\\ state[s] = "coding"', '  • only if state[s] is "coding"', { action: "TakeFirst", vars: ["state"] }],
  ["guard", "  /\\ probe[First(s)] = Free", "  • only if probe[First(s)] is Free", { action: "TakeFirst", vars: ["probe"] }],
  [
    "update",
    "  /\\ probe' = [probe EXCEPT ![First(s)] = s]",
    "  • next probe[First(s)] = s (others stay same)",
    { action: "TakeFirst", vars: ["probe"] },
  ],
  [
    "update",
    "  /\\ state' = [state EXCEPT ![s] = \"one_probe\"]",
    '  • next state[s] = "one_probe" (others stay same)',
    { action: "TakeFirst", vars: ["state"] },
  ],
  BLANK,
  ["action_header", "TakeSecond(s) ==", 'Step "TakeSecond(s)":', { action: "TakeSecond" }],
  [
    "guard",
    '  /\\ state[s] = "one_probe"',
    '  • only if state[s] is "one_probe"',
    { action: "TakeSecond", vars: ["state"] },
  ],
  [
    "guard",
    "  /\\ probe[Second(s)] = Free",
    "  • only if probe[Second(s)] is Free",
    { action: "TakeSecond", vars: ["probe"] },
  ],
  [
    "update",
    "  /\\ probe' = [probe EXCEPT ![Second(s)] = s]",
    "  • next probe[Second(s)] = s (others stay same)",
    { action: "TakeSecond", vars: ["probe"] },
  ],
  [
    "update",
    "  /\\ state' = [state EXCEPT ![s] = \"debugging\"]",
    '  • next state[s] = "debugging" (others stay same)',
    { action: "TakeSecond", vars: ["state"] },
  ],
  BLANK,
  ["action_header", "ReleaseBoth(s) ==", 'Step "ReleaseBoth(s)":', { action: "ReleaseBoth" }],
  [
    "guard",
    '  /\\ state[s] = "debugging"',
    '  • only if state[s] is "debugging"',
    { action: "ReleaseBoth", vars: ["state"] },
  ],
  [
    "update",
    "  /\\ probe' = [probe EXCEPT ![First(s)] = Free, ![Second(s)] = Free]",
    "  • next both probes of engineer s become Free",
    { action: "ReleaseBoth", vars: ["probe"] },
  ],
  [
    "update",
    "  /\\ state' = [state EXCEPT ![s] = \"coding\"]",
    '  • next state[s] = "coding" (others stay same)',
    { action: "ReleaseBoth", vars: ["state"] },
  ],
  BLANK,
  [
    "next",
    "Next == \\E s \\in Seats : TakeFirst(s) \\/ TakeSecond(s) \\/ ReleaseBoth(s)",
    "Allowed steps: pick any engineer s, run TakeFirst, TakeSecond, or ReleaseBoth",
  ],
  ["footer", "====", "End of model"],
];

export const DINING_STARTER_SPEC = defineSpec(
  {
    id: "ch05-dining-engineers-starter",
    moduleName: "DiningEngineers",
    title: "Dining Engineers (circular wait)",
    summary: "Three engineers each grab their left probe first; all three can end up waiting forever.",
    cfg: CFG,
    checkOptions: { deadlock: true },
  },
  [...head, ...starterOrdering, ...body],
);

export const DINING_FIXED_SPEC = defineSpec(
  {
    id: "ch05-dining-engineers-fixed",
    moduleName: "DiningEngineers",
    title: "Dining Engineers (ordered probes)",
    summary: "Every engineer grabs the lower-numbered probe first, so a circular wait can never form.",
    cfg: CFG,
    checkOptions: { deadlock: true },
  },
  [...head, ...fixedOrdering, ...body],
);

export const CHAPTER_05: LearnChapterDef = {
  index: 5,
  slug: "05-deadlock",
  title: "Deadlock & Concurrency Bugs",
  subtitle: "Three engineers, three shared probes, and a system that freezes without breaking a single rule.",
  estimatedMinutes: 14,
  toyName: "Dining Engineers",
  prerequisites: ["01-states", "02-nondeterminism", "03-invariants", "04-sets-functions"],
  conceptsIntroduced: [
    "Deadlock (exit code 11)",
    "-deadlock / CHECK_DEADLOCK FALSE",
    "EXTENDS Naturals",
    "% (modulo)",
    "< (less than)",
    "Guarded circular-wait actions",
    "Multi-key EXCEPT",
    "Resource ordering",
  ],
  directAnswerLead:
    "A deadlock is a reachable state where no action in Next is enabled: the system is stuck, yet every invariant can still hold. tiger-tla checks for deadlock by default and exits with code 11 when it finds one. The classic cause is a circular wait, and the classic fix is to acquire shared resources in one global order.",
  narrativeSections: [
    {
      heading: "A frozen system breaks no rules",
      paragraphs: [
        "In Chapter 3 you wrote invariants: statements that must hold in every reachable state. They catch states that are wrong. They say nothing about a system that simply stops. If three engineers each hold one probe and wait for a second one, nothing is oversold, nothing is negative, nothing is in two places at once. Every invariant you could write about probe ownership still passes. The lab has just stopped working.",
        "That is why tiger-tla treats deadlock as its own kind of failure. After exploring each state, the checker asks whether at least one action of Next can fire from it. If none can, it reports the shortest path to that state and exits with code 11, separate from the code 12 you saw for invariant violations.",
      ],
      callout: {
        kind: "pitfall",
        text: "Passing every INVARIANT does not mean the system keeps working. A system that cannot move trivially satisfies them all.",
      },
    },
    {
      heading: "Three engineers, three probes, one circle",
      paragraphs: [
        "The model uses EXTENDS Naturals for the numbers 0, 1, 2 and the operators % (remainder) and < (less than). Seats == 0..2 names the engineers, and the probes sit between them: engineer s needs probe s and probe (s + 1) % 3, so engineer 2 wraps around to probe 0. Free == 3 is a sentinel meaning nobody owns that probe.",
        "Each engineer goes coding -> one_probe -> debugging -> coding. TakeFirst(s) and TakeSecond(s) are guarded on the probe being Free, exactly like the Grant(c) guard from Chapter 4. ReleaseBoth(s) frees two entries of the same function in one step with a multi-key EXCEPT: [probe EXCEPT ![First(s)] = Free, ![Second(s)] = Free].",
      ],
    },
    {
      heading: "How the circle closes",
      paragraphs: [
        "With First(s) == s, every engineer reaches for the probe on the same side. The scheduler from Chapter 2 is free to let all three run TakeFirst before anyone runs TakeSecond. Now probe 0 belongs to engineer 0, probe 1 to engineer 1, probe 2 to engineer 2, and each engineer's Second probe is held by a neighbour. Every guard in Next is false. That is a circular wait, and the checker finds it at depth 4.",
        "Try it in the toy: press Everyone grabs First and watch the red wait-arrows close into a ring.",
      ],
    },
    {
      heading: "Breaking the cycle with a global order",
      paragraphs: [
        "A cycle needs every engineer to wait on the next one around the circle. If everyone picks up the lower-numbered probe first, the circle cannot close: engineers 0 and 2 both reach for probe 0 first, so one of them gets it and the other waits without holding anything. Somebody always ends up with both probes and can release them.",
        "In TLA+ the fix touches only the two definitions on lines 6 and 7. First(s) == IF s < (s + 1) % 3 THEN s ELSE (s + 1) % 3 takes the smaller neighbouring probe; Second(s) takes the larger. The model shrinks from 14 to 12 reachable states and every one of them has a way forward.",
      ],
      callout: {
        kind: "tip",
        text: "Real lock hierarchies work the same way: if every thread takes locks in one agreed order, a circular wait is impossible.",
      },
    },
    {
      heading: "When stopping is the point",
      paragraphs: [
        "Some systems are supposed to stop: a batch job that finishes, a protocol that decides and halts. For those, a final state with no enabled action is success, not failure. Turn deadlock checking off with the -deadlock flag on the command line or CHECK_DEADLOCK FALSE in the .cfg file. Keep it on for anything that should run forever.",
      ],
      callout: {
        kind: "note",
        text: "The -deadlock flag turns the deadlock check OFF. It does not ask for one; checking is already on by default.",
      },
    },
  ],
  prediction: {
    prompt:
      "Engineers 0, 1, and 2 each grab their First probe (0, 1, 2 respectively). How many actions in Next are enabled in that state?",
    options: [
      {
        id: "a",
        label: "3 — TakeSecond is enabled for everyone.",
        correct: false,
        explanation:
          "Every engineer's Second probe is held by the neighbour: engineer 0 needs probe 1 (held by 1), engineer 1 needs probe 2 (held by 2), engineer 2 needs probe 0 (held by 0). The guard probe[Second(s)] = Free fails for all three.",
      },
      {
        id: "b",
        label: "0 — the system is deadlocked.",
        correct: true,
        explanation:
          "Right. TakeFirst needs state \"coding\", TakeSecond needs a free Second probe, ReleaseBoth needs state \"debugging\". None hold, so no step is possible and tiger-tla stops with exit code 11.",
      },
      {
        id: "c",
        label: "1 — the scheduler picks one engineer to back off.",
        correct: false,
        explanation:
          "The scheduler can only choose among actions whose guards are true. Nothing in this spec lets an engineer put a probe back without debugging first, so there is nothing to choose.",
      },
    ],
  },
  starterSpec: DINING_STARTER_SPEC,
  fixedSpec: DINING_FIXED_SPEC,
  challenge: {
    goal: "Break the circular wait: make every engineer take the lower-numbered neighbouring probe first (lines 6–7), so the checker finds no deadlock with deadlock checking on.",
    hint: "First(s) == IF s < (s + 1) % 3 THEN s ELSE (s + 1) % 3 and Second(s) == IF s < (s + 1) % 3 THEN (s + 1) % 3 ELSE s. Engineer 2 then reaches for probe 0 before probe 2.",
    solutionTla: specSource(DINING_FIXED_SPEC),
    solutionCfg: CFG,
    verify: (res, tla, cfg) => {
      const problem = checkerProblem(res);
      if (problem !== null) return { passed: false, feedback: problem };
      if (res.status === "deadlock") {
        return {
          passed: false,
          feedback: `Deadlock at depth ${res.depth ?? "?"} (exit 11). Make every engineer take the lower-numbered neighbouring probe first.`,
        };
      }
      const src = stripTlaComments(tla);
      if (/\bCHECK_DEADLOCK\s+FALSE\b/.test(stripTlaComments(cfg))) {
        return { passed: false, feedback: "CHECK_DEADLOCK FALSE hides the deadlock instead of fixing it. Keep deadlock checking on." };
      }
      const next = definitionBody(src, "Next");
      if (next === null || /\bUNCHANGED\b/.test(next)) {
        return { passed: false, feedback: "Keep Next as TakeFirst \\/ TakeSecond \\/ ReleaseBoth: a stuttering step only hides the deadlock." };
      }
      const guarded =
        (definitionBody(src, "TakeFirst") ?? "").includes(squash("probe[First(s)] = Free")) &&
        (definitionBody(src, "TakeSecond") ?? "").includes(squash("probe[Second(s)] = Free"));
      if (!guarded) {
        return {
          passed: false,
          feedback: "Keep both probe guards (probe[First(s)] = Free and probe[Second(s)] = Free): an engineer may only take a free probe.",
        };
      }
      if (res.status !== "ok" || res.exit_code !== 0) {
        return { passed: false, feedback: `Checker returned ${res.status} (exit ${res.exit_code}).` };
      }
      const passed = res.distinct === 12;
      return {
        passed,
        feedback: passed
          ? "Deadlock-free! All 12 reachable states have at least one enabled step."
          : `No deadlock, but the model reaches ${res.distinct ?? "?"} states instead of 12. Change only First(s) and Second(s) on lines 6–7.`,
      };
    },
  },
  relatedPresetIds: ["philosophers", "blocking-handshake"],
  cliBridgeCommand: "ttla --diff-trace DiningEngineers.tla",
  mountToy: (host, ctx) => mountDiningEngineersToy(host, ctx),
};
