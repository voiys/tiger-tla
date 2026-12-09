/**
 * Chapter 8 — Closing the Loop: PlusCal, Traces & CI (`BankATM` + conform). Owned by P-03b.
 * Specs transcribed verbatim from refs/motion-and-curriculum-blueprint.md §4.
 * Module scope is DOM-free (the Edge Worker imports it via chapters/index.ts).
 */
import type { LearnChapterDef } from "../../../contracts.ts";
import { mountTraceConformanceToy } from "../toys/ch08-conform.ts";
import {
  BLANK,
  cfgHas,
  checkerProblem,
  defineSpec,
  definitionBody,
  specSource,
  splitPlusCal,
  type SpecRow,
} from "../toys/ch05to08-kit.ts";

const CFG = "SPECIFICATION Spec\nINVARIANT NoOverdraft\nCHECK_DEADLOCK FALSE\n";

const head: ReadonlyArray<SpecRow> = [
  ["header", "---- MODULE BankATM ----", "Model: BankATM (PlusCal)"],
  ["extends", "EXTENDS Integers", "Uses: whole numbers (Integers)"],
  BLANK,
  ["pluscal", "(* --algorithm BankATM {", 'Begin PlusCal algorithm "BankATM":'],
  ["variables", "  variable balance = 10;", "  Shared state: balance starts at 10", { vars: ["balance"] }],
  ["pluscal", "  process (ATM \\in {1, 2})", "  Run two concurrent processes: ATM 1 and ATM 2", { action: "ATM" }],
  ["variables", "  variable amt = 7;", "  Each ATM holds local amt = 7", { vars: ["amt"] }],
  ["pluscal", "  {", "  Steps for each ATM:"],
];

const starterSteps: ReadonlyArray<SpecRow> = [
  ["action_header", "    check:", '    Atomic step "check":', { action: "check" }],
  ["guard", "      if (balance >= amt) {", "      • if balance >= amt:", { action: "check", vars: ["balance", "amt"] }],
  [
    "update",
    "        deduct: balance := balance - amt;",
    '        Atomic step "deduct" (YIELD!): next balance = balance - amt',
    { action: "deduct", vars: ["balance"] },
  ],
];

const fixedSteps: ReadonlyArray<SpecRow> = [
  ["action_header", "    withdraw:", '    Atomic step "withdraw":', { action: "withdraw" }],
  ["guard", "      if (balance >= amt) {", "      • if balance >= amt:", { action: "withdraw", vars: ["balance", "amt"] }],
  [
    "update",
    "        balance := balance - amt;",
    "        • next balance = balance - amt (same atomic step!)",
    { action: "withdraw", vars: ["balance"] },
  ],
];

const tail: ReadonlyArray<SpecRow> = [
  ["pluscal", "      }", "      end if"],
  ["pluscal", "  }", "  end process"],
  ["pluscal", "} *)", "End PlusCal algorithm (auto-translated by ttla pcal)"],
  BLANK,
  [
    "invariant",
    "NoOverdraft == balance >= 0",
    'Safety rule "NoOverdraft": balance >= 0 must always hold',
    { rule: "NoOverdraft", vars: ["balance"] },
  ],
  ["footer", "====", "End of model"],
];

export const ATM_STARTER_SPEC = defineSpec(
  {
    id: "ch08-bank-atm-starter",
    moduleName: "BankATM",
    title: "Bank ATM in PlusCal (check, then yield, then deduct)",
    summary: "The deduct: label is a yield point, so both ATMs can pass the balance check before either deducts.",
    cfg: CFG,
    checkOptions: { deadlock: false },
  },
  [...head, ...starterSteps, ...tail],
);

export const ATM_FIXED_SPEC = defineSpec(
  {
    id: "ch08-bank-atm-fixed",
    moduleName: "BankATM",
    title: "Bank ATM in PlusCal (one atomic withdraw)",
    summary: "One withdraw: label makes check and deduct a single atomic step, so the balance never goes negative.",
    cfg: CFG,
    checkOptions: { deadlock: false },
  },
  [...head, ...fixedSteps, ...tail],
);

export const CHAPTER_08: LearnChapterDef = {
  index: 8,
  slug: "08-closing-the-loop",
  title: "Closing the Loop: PlusCal, Traces & CI",
  subtitle: "Write the algorithm like code, check it like math, then hold production logs to the same model.",
  estimatedMinutes: 22,
  toyName: "NDJSON Trace Conformance Stepper",
  prerequisites: [
    "01-states",
    "02-nondeterminism",
    "03-invariants",
    "04-sets-functions",
    "05-deadlock",
    "06-liveness",
    "07-protocols",
  ],
  conceptsIntroduced: [
    "PlusCal (* --algorithm ... *)",
    "Labels = atomic steps",
    "process",
    ":= (assignment)",
    "ttla pcal",
    "Trace conformance (ttla conform, --trace)",
    "NDJSON traces",
    "Exit codes 20 / 21 / 22 / 23",
    "--prove",
    "--por",
    "CI (voiys/tiger-tla@v0.10.0)",
  ],
  directAnswerLead:
    "PlusCal lets you write a concurrent algorithm as imperative code inside a TLA+ comment; ttla pcal translates it to TLA+, where every label becomes one atomic step. ttla conform (or --trace) then checks that NDJSON logs from the real system are behaviours of that model, exiting 20 on divergence. Run both in CI so the model and the code stay in step.",
  narrativeSections: [
    {
      heading: "PlusCal: the same model, written like code",
      paragraphs: [
        "Everything so far was plain TLA+: Init, Next, guards and primed variables. PlusCal is an algorithm language that compiles to exactly that. It lives inside a comment, (* --algorithm BankATM { ... } *), declares shared variables, and runs one or more processes. process (ATM \\in {1, 2}) starts two copies of the same code, each with its own local amt.",
        "Statements look imperative: balance := balance - amt is an assignment, and if (...) { ... } is a branch. ttla pcal BankATM.tla writes the translation into the file between BEGIN TRANSLATION and END TRANSLATION: an Init, one action per label, a Next that picks any process, and a Spec. The Learn studio does the same translation in the browser before every check.",
      ],
    },
    {
      heading: "Labels are where other processes can cut in",
      paragraphs: [
        "A label such as check: marks the start of an atomic step. Everything up to the next label runs as one TLA+ action, so another process can only run between labels. In the starter algorithm, check: tests balance >= amt and deduct: subtracts. That second label is a yield point: ATM 1 checks, ATM 2 checks, both see 10 >= 7, then both deduct and balance becomes -4.",
        "This is the same check-then-act race as the last ticket in Chapter 2, now hidden inside ordinary-looking code. NoOverdraft fails at depth 5 with exit code 12. Removing the deduct: label and naming the whole block withdraw: makes the check and the deduct one atomic step; the model shrinks to 4 states and the invariant holds.",
      ],
      callout: {
        kind: "pitfall",
        text: "Fewer labels means bigger atomic steps. That is only a valid fix if the real code makes the check and the update atomic too, with a lock or a transaction.",
      },
    },
    {
      heading: "Holding production to the model",
      paragraphs: [
        "A verified model only helps if the shipped code behaves like it. ttla conform BankATM.tla trace.ndjson reads a log of the real system, one JSON object per line (NDJSON), each holding observed variable values such as {\"balance\": 3, \"pc\": {\"1\": \"Done\", \"2\": \"withdraw\"}}. Variables a line leaves out are unconstrained. The checker keeps every model state consistent with the log so far; if no step of the model matches the next line, the trace diverged.",
        "The exit codes are specific. 20 means the trace diverged from the spec. 21 means the NDJSON trace could not be parsed. 22 means conform hit its state or depth limit. 23 means a coverage gate failed (--require-all-actions, --require-all-fields or --max-stutters, used with --trace). An INVARIANT broken along a matched trace still reports 12.",
      ],
      callout: {
        kind: "note",
        text: "The browser build of tiger-tla ships the model checker and the PlusCal translator, not conform. The toy replays traces with a JavaScript port of conform's matching rule; its exit codes match what the native CLI returns for the same files.",
      },
    },
    {
      heading: "Proofs, reductions, and CI",
      paragraphs: [
        "Two more flags finish the loop. --prove checks that an invariant is inductive: Init implies it, and any Next step from a state satisfying it keeps it true. When that holds, it holds for every reachable state without enumerating them. --por turns on certified partial-order reduction, which skips equivalent interleavings of independent steps during the search.",
        "Put it all in CI with the voiys/tiger-tla@v0.10.0 GitHub Action: translate PlusCal, model check, and replay a recorded trace on every pull request. A change that breaks the algorithm fails with 12, 11 or 13; a change that makes the code drift from the model fails conform with 20.",
      ],
      callout: {
        kind: "tip",
        text: "Record traces from integration tests rather than only from production: you get deterministic NDJSON files you can replay in CI on every commit.",
      },
    },
  ],
  prediction: {
    prompt:
      "In PlusCal, two statements separated by a label (check: then deduct:) allow another process to interleave between them. What happens if you remove the deduct: label?",
    options: [
      {
        id: "a",
        label: "PlusCal refuses to compile.",
        correct: false,
        explanation:
          "Labels only mark where atomic steps begin. Removing deduct: is valid PlusCal; the check and the deduct just merge into one step.",
      },
      {
        id: "b",
        label: "The balance check and balance := balance - amt run atomically in a single TLA+ transition, eliminating the overdraft.",
        correct: true,
        explanation:
          "Right. With no yield point between them, no other ATM can run after the check and before the deduct, so the second ATM sees balance 3 and skips. NoOverdraft holds in all 4 reachable states.",
      },
      {
        id: "c",
        label: "Both ATMs now deduct at once, making the overdraft worse.",
        correct: false,
        explanation:
          "Processes still take turns: each atomic step belongs to one process. Bigger steps mean fewer interleavings, not simultaneous ones.",
      },
    ],
  },
  starterSpec: ATM_STARTER_SPEC,
  fixedSpec: ATM_FIXED_SPEC,
  challenge: {
    goal: "Remove the deduct: yield point so checking and deducting run as one atomic withdraw: step, keeping NoOverdraft (balance >= 0) true across all interleavings.",
    hint: "Rename check: to withdraw: and drop the deduct: label so line 11 is just balance := balance - amt;",
    solutionTla: specSource(ATM_FIXED_SPEC),
    solutionCfg: CFG,
    verify: (res, tla, cfg) => {
      const problem = checkerProblem(res);
      if (problem !== null) return { passed: false, feedback: problem };
      if (res.status === "invariant") {
        return {
          passed: false,
          feedback: `Overdraft: ${res.violated_name ?? "NoOverdraft"} violated (exit 12). Remove the deduct: label so the check and the deduct run as one atomic step.`,
        };
      }
      const { algorithm, outside } = splitPlusCal(tla);
      if (algorithm === null) {
        return { passed: false, feedback: "Keep the model in PlusCal: the (* --algorithm BankATM { ... } *) block is missing." };
      }
      const invariant = definitionBody(outside, "NoOverdraft");
      if (invariant === null || !/^(?:balance\s*>=\s*0|0\s*<=\s*balance)$/.test(invariant) || !cfgHas(cfg, "INVARIANT", "NoOverdraft")) {
        return { passed: false, feedback: "Keep NoOverdraft == balance >= 0 (and INVARIANT NoOverdraft in the .cfg): fix the algorithm, not the rule." };
      }
      const intact =
        /\bbalance\s*=\s*10\s*;/.test(algorithm) &&
        /\bamt\s*=\s*7\s*;/.test(algorithm) &&
        /\bbalance\s*:=\s*balance\s*-\s*amt\b/.test(algorithm);
      if (!intact) {
        return {
          passed: false,
          feedback: "Keep balance = 10, amt = 7 and balance := balance - amt: only the labels should change.",
        };
      }
      if (res.status !== "ok" || res.exit_code !== 0) {
        return { passed: false, feedback: `Checker returned ${res.status} (exit ${res.exit_code}).` };
      }
      const passed = res.distinct === 4;
      return {
        passed,
        feedback: passed
          ? "PlusCal translated and verified: NoOverdraft holds in all 4 reachable states."
          : `No overdraft, but the model reaches ${res.distinct ?? "?"} states instead of 4. Use one withdraw: label with no label between the if and the deduct.`,
      };
    },
  },
  relatedPresetIds: ["pluscal-bank", "atm-withdraw", "pluscal-naive-lock"],
  cliBridgeCommand:
    "ttla pcal BankATM.tla && ttla conform BankATM.tla trace.ndjson && ttla --prove --por BankATM.tla",
  mountToy: (host, ctx) => mountTraceConformanceToy(host, ctx),
};
