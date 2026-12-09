/**
 * Chapter 3 — Safety Invariants (BankVault). DOM-free at module scope: the
 * Edge Worker imports this through LEARN_CHAPTERS.
 */
import type { LearnChapterDef } from "../../../contracts.ts";
import { defineSpec, specTla, type SpecHead, type SpecRow } from "../engine/spec.ts";
import {
  allStates,
  allTransitions,
  cfgChecksInvariant,
  cfgDisablesDeadlock,
  checkerSummary,
  definitionBody,
  hasCompleteGraph,
  intOf,
  reachableStates,
  verdict,
} from "../engine/verify.ts";
import { mountBankVaultToy } from "../toys/ch03-bank-vault.ts";

/** checking, savings and inFlight of one state (inFlight may be dropped by an atomic fix: counts as 0). */
const money = (state: Readonly<Record<string, string>> | undefined): { readonly c: number; readonly s: number; readonly f: number } => ({
  c: intOf(state?.checking),
  s: intOf(state?.savings),
  f: state?.inFlight === undefined ? 0 : intOf(state.inFlight),
});

/** TotalConserved must really constrain checking + savings (+ inFlight when money can be in flight) to 100. */
const conservesTotal = (body: string | null, inFlightUsed: boolean): boolean =>
  body !== null &&
  /\bchecking\b/.test(body) &&
  /\bsavings\b/.test(body) &&
  /\b100\b/.test(body) &&
  /=/.test(body) &&
  (!inFlightUsed || /\binFlight\b/.test(body)) &&
  !/\b(?:TRUE|FALSE)\b|\\\/|\\lor\b|=>|<=>|#|\/=|~/.test(body);

const r = String.raw;
const CFG = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT TotalConserved\n";

const head = (id: string, title: string, summary: string): SpecHead => ({
  id,
  moduleName: "BankVault",
  title,
  summary,
  cfg: CFG,
  checkOptions: { deadlock: true },
});

const prelude: ReadonlyArray<SpecRow> = [
  ["header", r`---- MODULE BankVault ----`, r`Model: BankVault`],
  ["extends", r`EXTENDS Integers`, r`Uses: whole numbers (Integers)`],
  ["comment", r`\* Moving 40 between checking and savings; non-atomic debit leaks money mid-flight.`, r`// Moving 40 between checking and savings; non-atomic debit leaks money mid-flight.`],
  ["variables", r`VARIABLES checking, savings, inFlight`, r`State tracked: checking, savings, inFlight`, { vars: ["checking", "savings", "inFlight"] }],
  ["blank", "", ""],
  ["init", r`Init ==`, r`Start state:`, { action: "Init" }],
  ["init", r`  /\ checking = 100`, r`  • checking starts as 100`, { action: "Init", vars: ["checking"] }],
  ["init", r`  /\ savings = 0`, r`  • savings starts as 0`, { action: "Init", vars: ["savings"] }],
  ["init", r`  /\ inFlight = 0`, r`  • inFlight starts as 0`, { action: "Init", vars: ["inFlight"] }],
  ["blank", "", ""],
];

const splitTransfer: ReadonlyArray<SpecRow> = [
  ["action_header", r`DebitChecking ==`, r`Step "DebitChecking":`, { action: "DebitChecking" }],
  ["guard", r`  /\ inFlight = 0`, r`  • only if inFlight is 0`, { action: "DebitChecking", vars: ["inFlight"] }],
  ["guard", r`  /\ checking >= 40`, r`  • only if checking >= 40`, { action: "DebitChecking", vars: ["checking"] }],
  ["update", r`  /\ checking' = checking - 40`, r`  • next checking = checking - 40`, { action: "DebitChecking", vars: ["checking"] }],
  ["update", r`  /\ inFlight' = 40`, r`  • next inFlight = 40`, { action: "DebitChecking", vars: ["inFlight"] }],
  ["frame", r`  /\ UNCHANGED savings`, r`  • keep savings unchanged`, { action: "DebitChecking", vars: ["savings"] }],
  ["blank", "", ""],
  ["action_header", r`CreditSavings ==`, r`Step "CreditSavings":`, { action: "CreditSavings" }],
  ["guard", r`  /\ inFlight = 40`, r`  • only if inFlight is 40`, { action: "CreditSavings", vars: ["inFlight"] }],
  ["update", r`  /\ savings' = savings + 40`, r`  • next savings = savings + 40`, { action: "CreditSavings", vars: ["savings"] }],
  ["update", r`  /\ inFlight' = 0`, r`  • next inFlight = 0`, { action: "CreditSavings", vars: ["inFlight"] }],
  ["frame", r`  /\ UNCHANGED checking`, r`  • keep checking unchanged`, { action: "CreditSavings", vars: ["checking"] }],
];

const atomicTransfer: ReadonlyArray<SpecRow> = [
  ["action_header", r`TransferToSavings ==`, r`Step "TransferToSavings":`, { action: "TransferToSavings" }],
  ["guard", r`  /\ inFlight = 0`, r`  • only if inFlight is 0`, { action: "TransferToSavings", vars: ["inFlight"] }],
  ["guard", r`  /\ checking >= 40`, r`  • only if checking >= 40`, { action: "TransferToSavings", vars: ["checking"] }],
  ["update", r`  /\ checking' = checking - 40`, r`  • next checking = checking - 40`, { action: "TransferToSavings", vars: ["checking"] }],
  ["update", r`  /\ savings' = savings + 40`, r`  • next savings = savings + 40`, { action: "TransferToSavings", vars: ["savings"] }],
  ["frame", r`  /\ UNCHANGED inFlight`, r`  • keep inFlight unchanged`, { action: "TransferToSavings", vars: ["inFlight"] }],
];

const tail = (next: SpecRow): ReadonlyArray<SpecRow> => [
  ["blank", "", ""],
  ["action_header", r`TransferBack ==`, r`Step "TransferBack":`, { action: "TransferBack" }],
  ["guard", r`  /\ inFlight = 0`, r`  • only if inFlight is 0`, { action: "TransferBack", vars: ["inFlight"] }],
  ["guard", r`  /\ savings >= 40`, r`  • only if savings >= 40`, { action: "TransferBack", vars: ["savings"] }],
  ["update", r`  /\ savings' = savings - 40`, r`  • next savings = savings - 40`, { action: "TransferBack", vars: ["savings"] }],
  ["update", r`  /\ checking' = checking + 40`, r`  • next checking = checking + 40`, { action: "TransferBack", vars: ["checking"] }],
  ["frame", r`  /\ UNCHANGED inFlight`, r`  • keep inFlight unchanged`, { action: "TransferBack", vars: ["inFlight"] }],
  ["blank", "", ""],
  next,
  ["blank", "", ""],
  ["invariant", r`TypeOK ==`, r`Safety rule "TypeOK":`, { rule: "TypeOK" }],
  ["invariant", r`  /\ checking \in 0..100`, r`  • checking is in 0..100`, { rule: "TypeOK", vars: ["checking"] }],
  ["invariant", r`  /\ savings \in 0..100`, r`  • savings is in 0..100`, { rule: "TypeOK", vars: ["savings"] }],
  ["invariant", r`  /\ inFlight \in {0, 40}`, r`  • inFlight is in {0, 40}`, { rule: "TypeOK", vars: ["inFlight"] }],
  ["blank", "", ""],
  ["invariant", r`TotalConserved == checking + savings = 100`, r`Safety rule "TotalConserved": checking + savings = 100`, { rule: "TotalConserved", vars: ["checking", "savings"] }],
  ["footer", r`====`, r`End of model`],
];

const starterSpec = defineSpec(
  head("ch03-bank-vault-starter", "BankVault.tla", "A two-step transfer that leaves $40 in flight between accounts."),
  [
    ...prelude,
    ...splitTransfer,
    ...tail(["next", r`Next == DebitChecking \/ CreditSavings \/ TransferBack`, r`Allowed steps: DebitChecking, or CreditSavings, or TransferBack`]),
  ],
);

const fixedSpec = defineSpec(
  head("ch03-bank-vault-fixed", "BankVault.tla (fixed)", "One atomic TransferToSavings step: money is never in flight."),
  [
    ...prelude,
    ...atomicTransfer,
    ...tail(["next", r`Next == TransferToSavings \/ TransferBack`, r`Allowed steps: TransferToSavings, or TransferBack`]),
  ],
);

export const CHAPTER_03: LearnChapterDef = {
  index: 3,
  slug: "03-invariants",
  title: "Safety Invariants",
  subtitle: "A rule that must hold in every reachable state, not just at the end.",
  estimatedMinutes: 15,
  toyName: "Bank Vault Transfer",
  prerequisites: ["01-states", "02-nondeterminism"],
  conceptsIntroduced: ["INVARIANT (.cfg)", "TypeOK", "\\in (membership)", "set literals {…}", "ranges a..b", "+", "BFS exploration"],
  directAnswerLead:
    "An invariant is a formula that must be true in every reachable state. You list it under INVARIANT in the .cfg file and tiger-tla checks it on each state it discovers, breadth-first, stopping at the first state that breaks it. Intermediate states count, so a transfer that is only correct once it finishes still fails.",
  narrativeSections: [
    {
      heading: "Invariants are checked on every state",
      paragraphs: [
        "tiger-tla explores the state space breadth-first: all states at depth 1, then every state one step away, and so on. Each newly discovered state is tested against every INVARIANT in the .cfg before exploration continues.",
        "Because exploration is breadth-first, the counterexample you get is a shortest path to the bad state.",
      ],
    },
    {
      heading: "TypeOK catches nonsense early",
      paragraphs: [
        "TypeOK uses set membership (\\in) to pin each variable to the values it is allowed to have: checking \\in 0..100, inFlight \\in {0, 40}. It's the cheapest invariant to write and it catches typos and out-of-range arithmetic before they turn into confusing traces.",
      ],
      callout: { kind: "tip", text: "Write TypeOK first in every spec. It documents your variables and is usually the first thing to fail when an action is wrong." },
    },
    {
      heading: "The bug: money in flight",
      paragraphs: [
        "DebitChecking takes $40 out of checking and parks it in inFlight. Only the next step, CreditSavings, puts it into savings. In between, checking + savings = 60, and TotalConserved fails at depth 2.",
        "Either move the money in one atomic step, or count inFlight in the conservation rule. The checker accepts both; the atomic version is what Apply fix installs.",
      ],
      callout: { kind: "pitfall", text: "An invariant must hold in every intermediate state, not just after the whole transaction completes." },
    },
  ],
  prediction: {
    prompt: "After DebitChecking runs, checking = 60, savings = 0, and inFlight = 40. Does TotalConserved == checking + savings = 100 hold at this state?",
    options: [
      { id: "a", label: "Yes, because CreditSavings will restore $40 on the next step.", correct: false, explanation: "An invariant is checked on every state, including the one mid-flight." },
      { id: "b", label: "No. 60 + 0 = 60, so TotalConserved fails at depth 2.", correct: true, explanation: "Correct. The checker reports exactly this state." },
    ],
  },
  starterSpec,
  fixedSpec,
  challenge: {
    goal: "Make the $40 transfer atomic (debit checking and credit savings in one action, or include inFlight in TotalConserved) so both TypeOK and TotalConserved hold in every reachable state.",
    hint: "Merge DebitChecking and CreditSavings into one action that updates checking and savings together, and update Next to match.",
    solutionTla: specTla(fixedSpec),
    solutionCfg: CFG,
    verify: (res, tla, cfg) => {
      const states = allStates(res);
      const init = res.graph?.init_indices ?? [];
      const reach = reachableStates(res);
      const start = money(states[init[0] ?? -1]);
      const inFlightUsed = states.some((state) => money(state).f !== 0);
      const badType = states.findIndex((state) => {
        const { c, s, f } = money(state);
        return !(c >= 0 && c <= 100 && s >= 0 && s <= 100 && (f === 0 || f === 40));
      });
      const leak = states.findIndex((state) => {
        const { c, s, f } = money(state);
        return c + s + f !== 100;
      });
      const reachesSavings = allTransitions(res).some(([from, to]) => reach.has(from) && money(states[to]).s >= 40);
      return verdict(
        [
          !cfgChecksInvariant(cfg, "TypeOK") && "The .cfg has to check INVARIANT TypeOK.",
          !cfgChecksInvariant(cfg, "TotalConserved") && "The .cfg has to check INVARIANT TotalConserved.",
          cfgDisablesDeadlock(cfg) && "Keep deadlock checking on: remove CHECK_DEADLOCK FALSE from the .cfg.",
          res.status === "invariant" &&
            `${res.violated_name ?? "An invariant"} breaks at depth ${res.depth ?? "?"}. Make the debit and credit one atomic step, or count inFlight in TotalConserved.`,
          !hasCompleteGraph(res) && `${checkerSummary(res)} Fix the spec, then press Check again.`,
          !conservesTotal(definitionBody(tla, "TotalConserved"), inFlightUsed) &&
            "TotalConserved has to keep saying that the money adds up to 100: checking + savings (plus inFlight, if money can be in flight) = 100.",
          (init.length !== 1 || start.c !== 100 || start.s !== 0 || start.f !== 0) && "The vault must start with checking = 100 and savings = 0.",
          badType !== -1 && `State ${badType + 1} breaks TypeOK: ${res.states_text?.[badType]?.replace(/\s*\n\s*/g, " ") ?? "?"}.`,
          leak !== -1 && `Money leaks in state ${leak + 1}: the accounts no longer add up to 100.`,
          !reachesSavings && "No step ever moves $40 into savings. Keep the transfer possible.",
        ],
        `Verified: TypeOK and TotalConserved hold in all ${reach.size} reachable vault states.`,
      );
    },
  },
  relatedPresetIds: ["bank-transfer", "atm-withdraw", "two-key-vault"],
  cliBridgeCommand: "ttla -workers auto --diff-trace BankVault.tla",
  mountToy: mountBankVaultToy,
};
