/**
 * Chapter 2 — Nondeterminism & Race Conditions (LastTicket). DOM-free at
 * module scope: the Edge Worker imports this through LEARN_CHAPTERS.
 */
import type { LearnChapterDef } from "../../../contracts.ts";
import { defineSpec, specTla, unquote, type SpecHead, type SpecRow } from "../engine/spec.ts";
import { allStates, cfgChecksInvariant, checkerSummary, hasCompleteGraph, intOf, reachableStates, verdict } from "../engine/verify.ts";
import { mountLastTicketToy } from "../toys/ch02-last-ticket.ts";

const r = String.raw;
const CFG = "INIT Init\nNEXT Next\nINVARIANT NeverOversold\n";

const head = (id: string, title: string, summary: string): SpecHead => ({
  id,
  moduleName: "LastTicket",
  title,
  summary,
  cfg: CFG,
  checkOptions: { deadlock: false },
});

const buyGuard = (action: string): SpecRow => ["guard", r`  /\ tickets > 0`, r`  • only if tickets > 0`, { action, vars: ["tickets"] }];

const rows = (fixed: boolean): ReadonlyArray<SpecRow> => [
  ["header", r`---- MODULE LastTicket ----`, r`Model: LastTicket`],
  ["extends", r`EXTENDS Integers`, r`Uses: whole numbers (Integers)`],
  ["comment", r`\* Two people try to buy the last concert ticket at the same time.`, r`// Two people try to buy the last concert ticket at the same time.`],
  ["variables", r`VARIABLES tickets, alice, bob`, r`State tracked: tickets, alice, bob`, { vars: ["tickets", "alice", "bob"] }],
  ["blank", "", ""],
  ["init", r`Init == tickets = 1 /\ alice = "browsing" /\ bob = "browsing"`, r`Start state: tickets = 1, alice = "browsing", bob = "browsing"`, { action: "Init", vars: ["tickets", "alice", "bob"] }],
  ["blank", "", ""],
  ["action_header", r`AliceChecks ==`, r`Step "AliceChecks":`, { action: "AliceChecks" }],
  ["guard", r`  /\ alice = "browsing"`, r`  • only if alice is "browsing"`, { action: "AliceChecks", vars: ["alice"] }],
  ["guard", r`  /\ tickets > 0`, r`  • only if tickets > 0`, { action: "AliceChecks", vars: ["tickets"] }],
  ["update", r`  /\ alice' = "buying"`, r`  • next alice = "buying"`, { action: "AliceChecks", vars: ["alice"] }],
  ["frame", r`  /\ UNCHANGED <<tickets, bob>>`, r`  • keep tickets and bob unchanged`, { action: "AliceChecks", vars: ["tickets", "bob"] }],
  ["blank", "", ""],
  ["action_header", r`AliceBuys ==`, r`Step "AliceBuys":`, { action: "AliceBuys" }],
  ["guard", r`  /\ alice = "buying"`, r`  • only if alice is "buying"`, { action: "AliceBuys", vars: ["alice"] }],
  ...(fixed ? [buyGuard("AliceBuys")] : []),
  ["update", r`  /\ tickets' = tickets - 1`, r`  • next tickets = tickets - 1`, { action: "AliceBuys", vars: ["tickets"] }],
  ["update", r`  /\ alice' = "done"`, r`  • next alice = "done"`, { action: "AliceBuys", vars: ["alice"] }],
  ["frame", r`  /\ UNCHANGED bob`, r`  • keep bob unchanged`, { action: "AliceBuys", vars: ["bob"] }],
  ["blank", "", ""],
  ["action_header", r`BobChecks ==`, r`Step "BobChecks":`, { action: "BobChecks" }],
  ["guard", r`  /\ bob = "browsing"`, r`  • only if bob is "browsing"`, { action: "BobChecks", vars: ["bob"] }],
  ["guard", r`  /\ tickets > 0`, r`  • only if tickets > 0`, { action: "BobChecks", vars: ["tickets"] }],
  ["update", r`  /\ bob' = "buying"`, r`  • next bob = "buying"`, { action: "BobChecks", vars: ["bob"] }],
  ["frame", r`  /\ UNCHANGED <<tickets, alice>>`, r`  • keep tickets and alice unchanged`, { action: "BobChecks", vars: ["tickets", "alice"] }],
  ["blank", "", ""],
  ["action_header", r`BobBuys ==`, r`Step "BobBuys":`, { action: "BobBuys" }],
  ["guard", r`  /\ bob = "buying"`, r`  • only if bob is "buying"`, { action: "BobBuys", vars: ["bob"] }],
  ...(fixed ? [buyGuard("BobBuys")] : []),
  ["update", r`  /\ tickets' = tickets - 1`, r`  • next tickets = tickets - 1`, { action: "BobBuys", vars: ["tickets"] }],
  ["update", r`  /\ bob' = "done"`, r`  • next bob = "done"`, { action: "BobBuys", vars: ["bob"] }],
  ["frame", r`  /\ UNCHANGED alice`, r`  • keep alice unchanged`, { action: "BobBuys", vars: ["alice"] }],
  ["blank", "", ""],
  ["next", r`Next == AliceChecks \/ AliceBuys \/ BobChecks \/ BobBuys`, r`Allowed steps: AliceChecks, or AliceBuys, or BobChecks, or BobBuys`],
  ["blank", "", ""],
  ["invariant", r`NeverOversold == tickets >= 0`, r`Safety rule "NeverOversold": tickets >= 0 must always hold`, { rule: "NeverOversold", vars: ["tickets"] }],
  ["footer", r`====`, r`End of model`],
];

const starterSpec = defineSpec(
  head("ch02-last-ticket-starter", "LastTicket.tla", "Two buyers check the stock, then both buy the single last ticket."),
  rows(false),
);

const fixedSpec = defineSpec(
  head("ch02-last-ticket-fixed", "LastTicket.tla (fixed)", "Each Buy step re-checks tickets > 0, so the race can no longer oversell."),
  rows(true),
);

export const CHAPTER_02: LearnChapterDef = {
  index: 2,
  slug: "02-nondeterminism",
  title: "Nondeterminism & Race Conditions",
  subtitle: "When two actors can move, the checker tries every order they could move in.",
  estimatedMinutes: 16,
  toyName: "The Last Ticket",
  prerequisites: ["01-states"],
  conceptsIntroduced: ["EXTENDS Integers", "/\\ (and)", "\\/ (or)", "named actions", "UNCHANGED", "interleaving", "counterexample traces"],
  directAnswerLead:
    "Nondeterminism means Next may allow several different steps from the same state. Writing Next as AliceChecks \\/ AliceBuys \\/ BobChecks \\/ BobBuys lets the model checker explore every interleaving of the two buyers, so it finds the one order where both pass the stock check before either buys and the last ticket is sold twice.",
  narrativeSections: [
    {
      heading: "Actions are named pieces of Next",
      paragraphs: [
        "Each action is a formula joined with /\\ (and): guard lines read the current state and decide whether the step is enabled, update lines say what the primed variables become.",
        "Next joins the actions with \\/ (or). In any state, every enabled action is a possible next step, and the checker follows all of them. That choice is the nondeterminism: nobody decides whether Alice or Bob moves first.",
      ],
    },
    {
      heading: "UNCHANGED is not optional",
      paragraphs: [
        "A step must say what happens to every variable. AliceChecks only changes alice, so it states UNCHANGED <<tickets, bob>>.",
        "Leave that line out and tickets' and bob' are unconstrained: the next state may hold any value at all for them, and the checker will report garbage states or refuse to enumerate them.",
      ],
      callout: { kind: "pitfall", text: "Forgetting UNCHANGED leaves omitted variables free to become anything. Every action must constrain every variable." },
    },
    {
      heading: "Reading the counterexample",
      paragraphs: [
        "NeverOversold says tickets >= 0 in every reachable state. The checker finds a 5-state trace that breaks it: both buyers check while tickets = 1, then both buy, leaving tickets = -1.",
        "Each Check step was correct on its own. The bug lives in the gap between checking and buying, which is exactly what interleaving exposes.",
      ],
      callout: { kind: "tip", text: "Fire AliceChecks, BobChecks, AliceBuys, BobBuys on the counter to replay the race by hand, then compare it with the trace in the graph." },
    },
  ],
  prediction: {
    prompt: "If Alice finishes buying before Bob even checks, tickets stops at 0. Which 4-step interleaving drives tickets to -1?",
    options: [
      { id: "a", label: "AliceChecks → AliceBuys → BobChecks → BobBuys", correct: false, explanation: "After AliceBuys, tickets = 0, so BobChecks is disabled." },
      { id: "b", label: "AliceChecks → BobChecks → AliceBuys → BobBuys", correct: true, explanation: "Correct. Both check while tickets = 1, then both buy without re-checking." },
      { id: "c", label: "AliceBuys → BobBuys", correct: false, explanation: "Neither can buy while still \"browsing\"." },
    ],
  },
  starterSpec,
  fixedSpec,
  challenge: {
    goal: "Add /\\ tickets > 0 inside both AliceBuys and BobBuys so the ticket count can never drop below 0.",
    hint: "The Check steps already guard on tickets > 0. The Buy steps have to re-check at the moment they take the ticket.",
    solutionTla: specTla(fixedSpec),
    solutionCfg: CFG,
    verify: (res, _tla, cfg) => {
      const states = allStates(res);
      const init = res.graph?.init_indices ?? [];
      const reach = [...reachableStates(res)];
      const who = (index: number, name: "alice" | "bob"): string => unquote(states[index]?.[name]);
      const tickets = (index: number): number => intOf(states[index]?.tickets);
      const start = init[0] ?? -1;
      const oversold = states.findIndex((state) => !(intOf(state.tickets) >= 0));
      return verdict(
        [
          !cfgChecksInvariant(cfg, "NeverOversold") && "The .cfg has to check INVARIANT NeverOversold.",
          res.status === "invariant" &&
            `Still overselling: ${res.violated_name ?? "an invariant"} breaks at depth ${res.depth ?? "?"}. Re-check tickets > 0 inside both Buy actions.`,
          !hasCompleteGraph(res) && `${checkerSummary(res)} Fix the spec, then press Check again.`,
          (init.length !== 1 || tickets(start) !== 1 || who(start, "alice") !== "browsing" || who(start, "bob") !== "browsing") &&
            'Init must start with tickets = 1 and both buyers "browsing".',
          oversold !== -1 && `State ${oversold + 1} has tickets = ${states[oversold]?.tickets ?? "?"}. The count must never drop below 0.`,
          reach.some((index) => who(index, "alice") === "done" && who(index, "bob") === "done") &&
            'Both buyers end up "done" with only one ticket. Only one of them may get it.',
          !reach.some((index) => who(index, "alice") === "done") && "Alice can never finish buying. Keep both buyers able to take the ticket.",
          !reach.some((index) => who(index, "bob") === "done") && "Bob can never finish buying. Keep both buyers able to take the ticket.",
        ],
        `Race fixed: NeverOversold holds in all ${reach.length} reachable states, and either buyer can still get the ticket.`,
      );
    },
  },
  relatedPresetIds: ["last-ticket", "double-charge", "race"],
  cliBridgeCommand: "ttla --diff-trace -deadlock LastTicket.tla",
  mountToy: mountLastTicketToy,
};
