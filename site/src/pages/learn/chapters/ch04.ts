/**
 * Chapter 4 — Sets, Functions & Quantifiers (LockService). DOM-free at module
 * scope: the Edge Worker imports this through LEARN_CHAPTERS.
 */
import type { LearnChapterDef } from "../../../contracts.ts";
import { defineSpec, parseFunctionValue, specTla, unquote, type SpecHead, type SpecRow } from "../engine/spec.ts";
import { allStates, cfgChecksInvariant, cfgDisablesDeadlock, checkerSummary, hasCompleteGraph, reachableStates, verdict } from "../engine/verify.ts";

const CLIENT_IDS = ["c1", "c2", "c3"] as const;
const CLIENT_STATUS = new Set(["idle", "waiting", "holding"]);
import { mountLockServiceToy } from "../toys/ch04-lock-service.ts";

const r = String.raw;
const CFG = 'CONSTANT Clients = {"c1", "c2", "c3"}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT MutualExclusion\n';

const head = (id: string, title: string, summary: string): SpecHead => ({
  id,
  moduleName: "LockService",
  title,
  summary,
  cfg: CFG,
  checkOptions: { deadlock: true },
});

const rows = (fixed: boolean): ReadonlyArray<SpecRow> => [
  ["header", r`---- MODULE LockService ----`, r`Model: LockService`],
  ["constant", r`CONSTANT Clients`, r`Setting: Clients (fixed set of client IDs)`, { vars: ["Clients"] }],
  ["variables", r`VARIABLES status, holder`, r`State tracked: status, holder`, { vars: ["status", "holder"] }],
  ["blank", "", ""],
  ["init", r`Init ==`, r`Start state:`, { action: "Init" }],
  ["init", r`  /\ status = [c \in Clients |-> "idle"]`, r`  • status starts as "idle" for every c in Clients`, { action: "Init", vars: ["status"] }],
  ["init", r`  /\ holder = "none"`, r`  • holder starts as "none"`, { action: "Init", vars: ["holder"] }],
  ["blank", "", ""],
  ["action_header", r`Request(c) ==`, r`Step "Request(c)":`, { action: "Request" }],
  ["guard", r`  /\ status[c] = "idle"`, r`  • only if status[c] is "idle"`, { action: "Request", vars: ["status"] }],
  ["update", r`  /\ status' = [status EXCEPT ![c] = "waiting"]`, r`  • next status[c] = "waiting" (others stay same)`, { action: "Request", vars: ["status"] }],
  ["frame", r`  /\ UNCHANGED holder`, r`  • keep holder unchanged`, { action: "Request", vars: ["holder"] }],
  ["blank", "", ""],
  ["action_header", r`Grant(c) ==`, r`Step "Grant(c)":`, { action: "Grant" }],
  ["guard", r`  /\ status[c] = "waiting"`, r`  • only if status[c] is "waiting"`, { action: "Grant", vars: ["status"] }],
  ...(fixed ? ([["guard", r`  /\ holder = "none"`, r`  • only if holder is "none"`, { action: "Grant", vars: ["holder"] }]] as const) : []),
  ["update", r`  /\ holder' = c`, r`  • next holder = c`, { action: "Grant", vars: ["holder"] }],
  ["update", r`  /\ status' = [status EXCEPT ![c] = "holding"]`, r`  • next status[c] = "holding" (others stay same)`, { action: "Grant", vars: ["status"] }],
  ["blank", "", ""],
  ["action_header", r`Release(c) ==`, r`Step "Release(c)":`, { action: "Release" }],
  ["guard", r`  /\ status[c] = "holding"`, r`  • only if status[c] is "holding"`, { action: "Release", vars: ["status"] }],
  ["guard", r`  /\ holder = c`, r`  • only if holder is c`, { action: "Release", vars: ["holder"] }],
  ["update", r`  /\ holder' = "none"`, r`  • next holder = "none"`, { action: "Release", vars: ["holder"] }],
  ["update", r`  /\ status' = [status EXCEPT ![c] = "idle"]`, r`  • next status[c] = "idle" (others stay same)`, { action: "Release", vars: ["status"] }],
  ["blank", "", ""],
  ["next", r`Next == \E c \in Clients : Request(c) \/ Grant(c) \/ Release(c)`, r`Allowed steps: pick any c in Clients, run Request, Grant, or Release`],
  ["blank", "", ""],
  ["invariant", r`TypeOK ==`, r`Safety rule "TypeOK":`, { rule: "TypeOK" }],
  ["invariant", r`  /\ status \in [Clients -> {"idle", "waiting", "holding"}]`, r`  • status maps every client in Clients to idle, waiting, or holding`, { rule: "TypeOK", vars: ["status"] }],
  ["invariant", r`  /\ holder \in Clients \cup {"none"}`, r`  • holder is either a client in Clients or "none"`, { rule: "TypeOK", vars: ["holder"] }],
  ["blank", "", ""],
  ["invariant", r`MutualExclusion ==`, r`Safety rule "MutualExclusion":`, { rule: "MutualExclusion" }],
  ["invariant", r`  \A a, b \in Clients : (status[a] = "holding" /\ status[b] = "holding") => a = b`, r`  for every pair a, b in Clients: if both hold the lock, a must equal b`, { rule: "MutualExclusion", vars: ["status"] }],
  ["footer", r`====`, r`End of model`],
];

const starterSpec = defineSpec(
  head("ch04-lock-service-starter", "LockService.tla", "A lock server that grants without checking whether someone already holds the lock."),
  rows(false),
);

const fixedSpec = defineSpec(
  head("ch04-lock-service-fixed", "LockService.tla (fixed)", "Grant(c) requires holder = \"none\", so at most one client holds the lock."),
  rows(true),
);

export const CHAPTER_04: LearnChapterDef = {
  index: 4,
  slug: "04-sets-functions",
  title: "Sets, Functions & Quantifiers",
  subtitle: "Model N clients at once with functions, then state rules over all of them.",
  estimatedMinutes: 18,
  toyName: "Distributed Lock Service",
  prerequisites: ["01-states", "02-nondeterminism", "03-invariants"],
  conceptsIntroduced: ["CONSTANT", "[x \\in S |-> e]", "[S -> T]", "EXCEPT", "\\cup", "\\E (exists)", "\\A (for all)", "=> (implies)", "parameterized actions"],
  directAnswerLead:
    "TLA+ models many identical processes with a CONSTANT set and functions over it: status = [c \\in Clients |-> \"idle\"] gives every client its own entry. Parameterized actions like Grant(c), combined with \\E c \\in Clients in Next, let any client move, and \\A states rules about every pair of clients at once.",
  narrativeSections: [
    {
      heading: "Functions map clients to states",
      paragraphs: [
        "CONSTANT Clients is a set the .cfg file fills in: {\"c1\", \"c2\", \"c3\"}. The function constructor [c \\in Clients |-> \"idle\"] builds one entry per client, and [Clients -> {...}] is the set of all such functions, which TypeOK uses to bound status.",
        "To change one entry you build a new function: [status EXCEPT ![c] = \"waiting\"] is status with only c's entry replaced.",
      ],
      callout: { kind: "pitfall", text: "status[c]' = \"waiting\" is not how you update one entry. Write status' = [status EXCEPT ![c] = \"waiting\"] so every other client's entry is pinned too." },
    },
    {
      heading: "\\E picks a client, \\A checks them all",
      paragraphs: [
        "Next == \\E c \\in Clients : Request(c) \\/ Grant(c) \\/ Release(c) says some client takes some step. The checker tries every client for every action, so three clients give up to nine candidate steps per state.",
        "MutualExclusion uses \\A a, b \\in Clients to look at every pair. The pair (c1, c1) is included, which is why the rule ends with => a = b instead of claiming two holders never exist.",
      ],
    },
    {
      heading: "The bug: two keys",
      paragraphs: [
        "Grant(c) sets holder' = c without checking that the lock is free. If c1 holds the lock and c2 is waiting, Grant(\"c2\") is still enabled, and afterwards both status[\"c1\"] and status[\"c2\"] are \"holding\".",
        "Add the missing guard so a grant only happens while holder = \"none\".",
      ],
      callout: { kind: "tip", text: "Hover Grant(c) in the spec: every Grant edge in the state graph lights up, whichever client it was for." },
    },
  ],
  prediction: {
    prompt: "In Grant(c), the server sets holder' = c without checking holder = \"none\". If c1 is already holding the lock and c2 is waiting, what happens when Grant(\"c2\") fires?",
    options: [
      { id: "a", label: "c1 is automatically kicked back to \"idle\".", correct: false, explanation: "EXCEPT ![c] = \"holding\" leaves status[\"c1\"] untouched." },
      { id: "b", label: "Both status[\"c1\"] and status[\"c2\"] equal \"holding\", which breaks MutualExclusion.", correct: true, explanation: "Correct. Nothing in Grant(c) looks at who already holds the lock." },
    ],
  },
  starterSpec,
  fixedSpec,
  challenge: {
    goal: "Add /\\ holder = \"none\" inside Grant(c) so at most one client can hold the lock at any moment.",
    hint: "Grant needs a second guard line next to status[c] = \"waiting\".",
    solutionTla: specTla(fixedSpec),
    solutionCfg: CFG,
    verify: (res, _tla, cfg) => {
      const states = allStates(res).map((state) => {
        const fn = parseFunctionValue(state.status);
        const status = Object.fromEntries(Object.entries(fn).map(([client, value]) => [client, unquote(value)]));
        return { status, holder: unquote(state.holder), holding: Object.keys(status).filter((client) => status[client] === "holding") };
      });
      const init = res.graph?.init_indices ?? [];
      const start = states[init[0] ?? -1];
      const reach = [...reachableStates(res)];
      const wrongClients = states.findIndex((state) => {
        const keys = Object.keys(state.status).sort();
        return keys.length !== CLIENT_IDS.length || CLIENT_IDS.some((client, index) => keys[index] !== client);
      });
      const badType = states.findIndex(
        (state) => !Object.values(state.status).every((value) => CLIENT_STATUS.has(value)) || !(state.holder === "none" || (CLIENT_IDS as ReadonlyArray<string>).includes(state.holder)),
      );
      const twoHolders = states.findIndex((state) => state.holding.length > 1);
      const neverHolds = CLIENT_IDS.filter((client) => !reach.some((index) => states[index]?.status[client] === "holding"));
      return verdict(
        [
          !cfgChecksInvariant(cfg, "TypeOK") && "The .cfg has to check INVARIANT TypeOK.",
          !cfgChecksInvariant(cfg, "MutualExclusion") && "The .cfg has to check INVARIANT MutualExclusion.",
          cfgDisablesDeadlock(cfg) && "Keep deadlock checking on: remove CHECK_DEADLOCK FALSE from the .cfg.",
          res.status === "invariant" &&
            `${res.violated_name ?? "An invariant"} breaks at depth ${res.depth ?? "?"}. Require holder = "none" before granting.`,
          !hasCompleteGraph(res) && `${checkerSummary(res)} Fix the spec, then press Check again.`,
          wrongClients !== -1 && "Clients must stay exactly c1, c2 and c3.",
          (init.length !== 1 || start === undefined || start.holder !== "none" || CLIENT_IDS.some((client) => start.status[client] !== "idle")) &&
            'Every client must start "idle", with holder = "none".',
          badType !== -1 && `State ${badType + 1} breaks TypeOK.`,
          twoHolders !== -1 && `In state ${twoHolders + 1}, ${states[twoHolders]?.holding.join(" and ") ?? "two clients"} hold the lock at once.`,
          neverHolds.length > 0 && `${neverHolds.join(", ")} can never get the lock. Every client must still be able to hold it.`,
        ],
        `Mutual exclusion holds in all ${reach.length} reachable states, and each of the 3 clients can get the lock.`,
      );
    },
  },
  relatedPresetIds: ["lease-lock", "ticket-lock", "auto-symmetry-locks"],
  cliBridgeCommand: "ttla -workers auto --auto-symmetry LockService.tla",
  mountToy: mountLockServiceToy,
};
