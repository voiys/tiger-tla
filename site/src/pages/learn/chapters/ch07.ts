/**
 * Chapter 7 — Real-World Protocols: Two-Phase Commit (`TwoPhaseCommit`). Owned by P-03b.
 * Specs transcribed verbatim from refs/motion-and-curriculum-blueprint.md §4.
 * Module scope is DOM-free (the Edge Worker imports it via chapters/index.ts).
 */
import type { LearnChapterDef } from "../../../contracts.ts";
import { mountTwoPhaseCommitToy } from "../toys/ch07-two-phase.ts";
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

/** Unanimity guards: `prepared = RMs`, `RMs = prepared`, `RMs \subseteq prepared`, `\A r \in RMs : r \in prepared`. */
const UNANIMOUS =
  /prepared\s*=\s*RMs\b|\bRMs\s*=\s*prepared\b|\bRMs\s*\\subseteq\s*prepared\b|\\A\s*(\w+)\s*\\in\s*RMs\s*:\s*\1\s*\\in\s*prepared\b/;

const CONSISTENT_BODY =
  /^\\A\s*r1\s*,\s*r2\s*\\in\s*RMs\s*:\s*~\s*\(\s*rmState\[r1\]\s*=\s*"committed"\s*\/\\\s*rmState\[r2\]\s*=\s*"aborted"\s*\)$/;

const CFG = 'CONSTANT RMs = {"rm1", "rm2", "rm3"}\nINIT Init\nNEXT Next\nINVARIANT Consistent\nCHECK_DEADLOCK FALSE\n';

const before: ReadonlyArray<SpecRow> = [
  ["header", "---- MODULE TwoPhaseCommit ----", "Model: TwoPhaseCommit"],
  ["constant", "CONSTANT RMs", "Setting: RMs (set of resource manager nodes)", { vars: ["RMs"] }],
  [
    "variables",
    "VARIABLES rmState, tmState, prepared, msgs",
    "State tracked: rmState, tmState, prepared, msgs",
    { vars: ["rmState", "tmState", "prepared", "msgs"] },
  ],
  BLANK,
  ["init", "Init ==", "Start state:", { action: "Init" }],
  [
    "init",
    '  /\\ rmState = [r \\in RMs |-> "working"]',
    '  • rmState starts as "working" for every node r',
    { action: "Init", vars: ["rmState"] },
  ],
  ["init", '  /\\ tmState = "init"', '  • coordinator tmState starts as "init"', { action: "Init", vars: ["tmState"] }],
  ["init", "  /\\ prepared = {}", "  • prepared vote set starts empty ({})", { action: "Init", vars: ["prepared"] }],
  ["init", "  /\\ msgs = {}", "  • network message bag msgs starts empty ({})", { action: "Init", vars: ["msgs"] }],
  BLANK,
  ["action_header", "Prepare(r) ==", 'Step "Prepare(r)":', { action: "Prepare" }],
  ["guard", '  /\\ rmState[r] = "working"', '  • only if rmState[r] is "working"', { action: "Prepare", vars: ["rmState"] }],
  [
    "update",
    "  /\\ rmState' = [rmState EXCEPT ![r] = \"prepared\"]",
    '  • next rmState[r] = "prepared" (others stay same)',
    { action: "Prepare", vars: ["rmState"] },
  ],
  [
    "update",
    '  /\\ msgs\' = msgs \\cup {[type |-> "prepared", rm |-> r]}',
    '  • next msgs adds {type: "prepared", rm: r}',
    { action: "Prepare", vars: ["msgs"] },
  ],
  [
    "frame",
    "  /\\ UNCHANGED <<tmState, prepared>>",
    "  • keep tmState and prepared unchanged",
    { action: "Prepare", vars: ["tmState", "prepared"] },
  ],
  BLANK,
  ["action_header", "CrashAbort(r) ==", 'Step "CrashAbort(r)" (fault injection):', { action: "CrashAbort" }],
  [
    "guard",
    '  /\\ rmState[r] = "working"',
    '  • only if rmState[r] is "working"',
    { action: "CrashAbort", vars: ["rmState"] },
  ],
  [
    "update",
    "  /\\ rmState' = [rmState EXCEPT ![r] = \"aborted\"]",
    '  • next rmState[r] = "aborted" (node gives up)',
    { action: "CrashAbort", vars: ["rmState"] },
  ],
  [
    "frame",
    "  /\\ UNCHANGED <<tmState, prepared, msgs>>",
    "  • keep tmState, prepared, and msgs unchanged",
    { action: "CrashAbort", vars: ["tmState", "prepared", "msgs"] },
  ],
  BLANK,
  ["action_header", "ReceivePrepared(r) ==", 'Step "ReceivePrepared(r)":', { action: "ReceivePrepared" }],
  [
    "guard",
    '  /\\ tmState = "init"',
    '  • only if tmState is "init"',
    { action: "ReceivePrepared", vars: ["tmState"] },
  ],
  [
    "guard",
    '  /\\ [type |-> "prepared", rm |-> r] \\in msgs',
    "  • only if prepared vote from r is in msgs",
    { action: "ReceivePrepared", vars: ["msgs"] },
  ],
  [
    "update",
    "  /\\ prepared' = prepared \\cup {r}",
    "  • next prepared adds r",
    { action: "ReceivePrepared", vars: ["prepared"] },
  ],
  [
    "frame",
    "  /\\ UNCHANGED <<rmState, tmState, msgs>>",
    "  • keep rmState, tmState, and msgs unchanged",
    { action: "ReceivePrepared", vars: ["rmState", "tmState", "msgs"] },
  ],
  BLANK,
  ["action_header", "Commit ==", 'Step "Commit" (coordinator decision):', { action: "Commit" }],
  ["guard", '  /\\ tmState = "init"', '  • only if tmState is "init"', { action: "Commit", vars: ["tmState"] }],
];

const starterCommitGuard: SpecRow = [
  "guard",
  "  /\\ prepared # {}",
  "  • only if prepared is non-empty (BUG: doesn't wait for all!)",
  { action: "Commit", vars: ["prepared"] },
];

const fixedCommitGuard: SpecRow = [
  "guard",
  "  /\\ prepared = RMs",
  "  • only if every node in RMs is in prepared",
  { action: "Commit", vars: ["prepared"] },
];

const after: ReadonlyArray<SpecRow> = [
  ["update", '  /\\ tmState\' = "committed"', '  • next tmState = "committed"', { action: "Commit", vars: ["tmState"] }],
  [
    "update",
    '  /\\ msgs\' = msgs \\cup {[type |-> "commit"]}',
    '  • next msgs broadcasts {type: "commit"}',
    { action: "Commit", vars: ["msgs"] },
  ],
  [
    "frame",
    "  /\\ UNCHANGED <<rmState, prepared>>",
    "  • keep rmState and prepared unchanged",
    { action: "Commit", vars: ["rmState", "prepared"] },
  ],
  BLANK,
  ["action_header", "Abort ==", 'Step "Abort" (coordinator decision):', { action: "Abort" }],
  ["guard", '  /\\ tmState = "init"', '  • only if tmState is "init"', { action: "Abort", vars: ["tmState"] }],
  ["update", '  /\\ tmState\' = "aborted"', '  • next tmState = "aborted"', { action: "Abort", vars: ["tmState"] }],
  [
    "update",
    '  /\\ msgs\' = msgs \\cup {[type |-> "abort"]}',
    '  • next msgs broadcasts {type: "abort"}',
    { action: "Abort", vars: ["msgs"] },
  ],
  [
    "frame",
    "  /\\ UNCHANGED <<rmState, prepared>>",
    "  • keep rmState and prepared unchanged",
    { action: "Abort", vars: ["rmState", "prepared"] },
  ],
  BLANK,
  ["action_header", "ReceiveDecision(r) ==", 'Step "ReceiveDecision(r)":', { action: "ReceiveDecision" }],
  [
    "guard",
    '  \\/ /\\ [type |-> "commit"] \\in msgs',
    "  • either: commit broadcast is in msgs",
    { action: "ReceiveDecision", vars: ["msgs"] },
  ],
  [
    "update",
    "     /\\ rmState' = [rmState EXCEPT ![r] = \"committed\"]",
    '    and next rmState[r] = "committed"',
    { action: "ReceiveDecision", vars: ["rmState"] },
  ],
  [
    "frame",
    "     /\\ UNCHANGED <<tmState, prepared, msgs>>",
    "    and keep tmState, prepared, msgs unchanged",
    { action: "ReceiveDecision", vars: ["tmState", "prepared", "msgs"] },
  ],
  [
    "guard",
    '  \\/ /\\ [type |-> "abort"] \\in msgs',
    "  • or: abort broadcast is in msgs",
    { action: "ReceiveDecision", vars: ["msgs"] },
  ],
  [
    "guard",
    '     /\\ rmState[r] # "committed"',
    '    and only if rmState[r] is not "committed"',
    { action: "ReceiveDecision", vars: ["rmState"] },
  ],
  [
    "update",
    "     /\\ rmState' = [rmState EXCEPT ![r] = \"aborted\"]",
    '    and next rmState[r] = "aborted"',
    { action: "ReceiveDecision", vars: ["rmState"] },
  ],
  [
    "frame",
    "     /\\ UNCHANGED <<tmState, prepared, msgs>>",
    "    and keep tmState, prepared, msgs unchanged",
    { action: "ReceiveDecision", vars: ["tmState", "prepared", "msgs"] },
  ],
  BLANK,
  ["next", "Next ==", "Allowed steps:"],
  ["next", "  \\/ Commit \\/ Abort", "  • Commit, or Abort"],
  [
    "next",
    "  \\/ \\E r \\in RMs : Prepare(r) \\/ CrashAbort(r) \\/ ReceivePrepared(r) \\/ ReceiveDecision(r)",
    "  • or pick any r in RMs: Prepare, CrashAbort, ReceivePrepared, ReceiveDecision",
  ],
  BLANK,
  ["invariant", "Consistent ==", 'Safety rule "Consistent":', { rule: "Consistent" }],
  [
    "invariant",
    '  \\A r1, r2 \\in RMs : ~(rmState[r1] = "committed" /\\ rmState[r2] = "aborted")',
    "  for every pair r1, r2: never one committed while another aborted",
    { rule: "Consistent", vars: ["rmState"] },
  ],
  ["footer", "====", "End of model"],
];

export const TPC_STARTER_SPEC = defineSpec(
  {
    id: "ch07-two-phase-commit-starter",
    moduleName: "TwoPhaseCommit",
    title: "Two-Phase Commit (premature commit)",
    summary: "The coordinator commits as soon as one node has prepared, so another node can abort: split brain.",
    cfg: CFG,
    checkOptions: { deadlock: false },
  },
  [...before, starterCommitGuard, ...after],
);

export const TPC_FIXED_SPEC = defineSpec(
  {
    id: "ch07-two-phase-commit-fixed",
    moduleName: "TwoPhaseCommit",
    title: "Two-Phase Commit (unanimous prepare)",
    summary: "The coordinator commits only once every resource manager has prepared, so all nodes agree.",
    cfg: CFG,
    checkOptions: { deadlock: false },
  },
  [...before, fixedCommitGuard, ...after],
);

export const CHAPTER_07: LearnChapterDef = {
  index: 7,
  slug: "07-protocols",
  title: "Real-World Protocols: Two-Phase Commit",
  subtitle: "One coordinator, three databases, an unreliable network, and a single rule: all commit or none do.",
  estimatedMinutes: 20,
  toyName: "Coordinator + 3 Resource Managers",
  prerequisites: [
    "01-states",
    "02-nondeterminism",
    "03-invariants",
    "04-sets-functions",
    "05-deadlock",
    "06-liveness",
  ],
  conceptsIntroduced: [
    "Records [type |-> ..., rm |-> ...]",
    "Message bags (msgs \\cup {...})",
    "Empty set {}",
    "# (not equal)",
    "~ (not)",
    "Fault injection (CrashAbort)",
    "Distributed agreement invariant",
    "Quorum intersection (Paxos intuition)",
  ],
  directAnswerLead:
    "Two-phase commit makes several resource managers agree to commit or abort a transaction together. The coordinator collects prepared votes, then broadcasts one decision. Modelled in TLA+ with a message bag and a crash action, tiger-tla checks the agreement invariant across every interleaving and fault. Committing before all nodes have prepared lets one node commit while another aborts.",
  narrativeSections: [
    {
      heading: "The protocol in one paragraph",
      paragraphs: [
        "A transaction touches three databases, the resource managers rm1, rm2 and rm3. Phase one: each resource manager either prepares (promises it can commit and sends a prepared vote) or gives up and aborts. Phase two: the coordinator, also called the transaction manager, reads the votes and broadcasts a single decision, commit or abort. Every resource manager then applies that decision.",
        "The safety rule is all-or-nothing. Consistent says no two resource managers r1, r2 may ever be committed and aborted at the same time: \\A r1, r2 \\in RMs : ~(rmState[r1] = \"committed\" /\\ rmState[r2] = \"aborted\"). The ~ is logical not.",
      ],
    },
    {
      heading: "Messages as records in a bag",
      paragraphs: [
        "Messages are records: [type |-> \"prepared\", rm |-> r] is a record with two fields, read back with the same field names. The network is a set msgs that starts empty ({}) and only grows: sending is msgs' = msgs \\cup {m}. Nothing is ever removed.",
        "That one choice models a hostile network for free. Because receive actions only check that a message is in msgs, the scheduler from Chapter 2 can deliver messages late, in any order, more than once, or never. You do not write a lossy network; you just never promise delivery.",
      ],
      callout: {
        kind: "tip",
        text: "A grow-only message bag is the standard TLA+ idiom for networks that lose, duplicate and reorder messages.",
      },
    },
    {
      heading: "Injecting faults",
      paragraphs: [
        "CrashAbort(r) is a fault written as an ordinary action: a working resource manager can give up at any moment. The checker treats it like every other step, so every crash at every possible moment is explored. In the toy, the red CrashAbort buttons fire exactly this action.",
        "The bug sits on line 30. Commit only requires prepared # {} (# is not-equal): one prepared vote is enough. So rm1 prepares, the coordinator receives that vote, rm2 crashes, the coordinator commits, rm1 receives the commit. Now rm1 is committed and rm2 is aborted. tiger-tla finds this split brain at depth 6.",
      ],
      callout: {
        kind: "pitfall",
        text: "Deadlock checking is off here (CHECK_DEADLOCK FALSE) on purpose: once the decision is delivered the protocol is done, and that final state is success, not a deadlock.",
      },
    },
    {
      heading: "From 2PC to Paxos",
      paragraphs: [
        "The fix requires prepared = RMs: wait for a vote from every node before committing. The checker then explores 288 states and finds no split brain. But unanimity has a cost: if the coordinator itself stops after collecting the votes, prepared resource managers can only wait, because nobody else knows the decision.",
        "Paxos-style commit protocols replace \"every node\" with \"a majority\". Any two majorities of the same group share at least one member, so two conflicting decisions can never both be accepted. That overlap, Q1 ∩ Q2 ≠ {}, does the job that unanimity does here, while tolerating crashed nodes.",
      ],
      callout: {
        kind: "note",
        text: "The playground's paxos-voting preset models single-decree Paxos voting with exactly this quorum-intersection argument.",
      },
    },
  ],
  prediction: {
    prompt:
      "In the starter spec, Commit only requires prepared # {} (at least one RM prepared). If rm1 prepares and rm2 crashes (CrashAbort), what breaks?",
    options: [
      {
        id: "a",
        label: "The coordinator blocks forever.",
        correct: false,
        explanation:
          "Once the coordinator has received rm1's vote, prepared = {\"rm1\"}, which is not {}, so Commit is enabled and fires.",
      },
      {
        id: "b",
        label: "rm1 commits while rm2 is already aborted: a split-brain transaction violating Consistent.",
        correct: true,
        explanation:
          "Right. The commit broadcast reaches rm1, which becomes \"committed\" while rm2 stays \"aborted\". tiger-tla reports Consistent violated with exit code 12.",
      },
      {
        id: "c",
        label: "Nothing: rm2 will receive the commit and recover.",
        correct: false,
        explanation:
          "Receiving the commit could flip rm2 later, but the invariant is checked in every state, and the state where rm1 is committed and rm2 still aborted is reachable first.",
      },
    ],
  },
  starterSpec: TPC_STARTER_SPEC,
  fixedSpec: TPC_FIXED_SPEC,
  challenge: {
    goal: "Fix Commit on line 30 so the coordinator waits until every resource manager has prepared.",
    hint: "Replace prepared # {} with prepared = RMs.",
    solutionTla: specSource(TPC_FIXED_SPEC),
    solutionCfg: CFG,
    verify: (res, tla, cfg) => {
      const problem = checkerProblem(res);
      if (problem !== null) return { passed: false, feedback: problem };
      if (res.status === "invariant") {
        return {
          passed: false,
          feedback: `Split brain: ${res.violated_name ?? "Consistent"} violated (exit 12). Commit must wait until every RM has prepared (prepared = RMs).`,
        };
      }
      const src = stripTlaComments(tla);
      const consistent = definitionBody(src, "Consistent");
      if (consistent === null || !CONSISTENT_BODY.test(consistent) || !cfgHas(cfg, "INVARIANT", "Consistent")) {
        return {
          passed: false,
          feedback: "Keep the Consistent invariant exactly as written (and checked in the .cfg): fix Commit, not the safety rule.",
        };
      }
      if (res.status !== "ok" || res.exit_code !== 0) {
        return { passed: false, feedback: `Checker returned ${res.status} (exit ${res.exit_code}).` };
      }
      const passed = res.distinct === 288;
      const unanimous = UNANIMOUS.test(definitionBody(src, "Commit") ?? "");
      return {
        passed,
        feedback: passed
          ? "All-or-nothing verified across all 288 reachable cluster states and every crash interleaving!"
          : unanimous
            ? `Commit waits for every RM, but the model reaches ${res.distinct ?? "?"} states instead of 288. Change only the Commit guard; keep every other action (including CrashAbort).`
            : `No split brain, but the model reaches ${res.distinct ?? "?"} states instead of 288. Replace prepared # {} with prepared = RMs and leave the rest alone.`,
      };
    },
  },
  relatedPresetIds: ["two-phase-commit", "tpc-buggy", "paxos-voting"],
  cliBridgeCommand: "ttla -workers auto --diff-trace TwoPhaseCommit.tla",
  mountToy: (host, ctx) => mountTwoPhaseCommitToy(host, ctx),
};
