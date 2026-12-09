/**
 * Hero `LastTicket` spec (BP §4 HERO SPEC), transcribed 1:1 from the line table.
 * Pure data, zero DOM at module scope: the Edge Worker and tests may import it.
 *
 * HERO_SPEC is the buggy 35-line model; HERO_FIXED_SPEC adds the
 * `/\ tickets > 0` guard after BP lines 15 and 27 (37 lines). Both satisfy
 * `lines.length === tla.split("\n").length` and `line === index + 1`.
 */
import type { BilingualLine, BilingualLineRole, BilingualSpec } from "../../contracts.ts";

export type HeroAction = "AliceChecks" | "AliceBuys" | "BobChecks" | "BobBuys";

export const HERO_ACTIONS: ReadonlyArray<HeroAction> = ["AliceChecks", "AliceBuys", "BobChecks", "BobBuys"];

export const isHeroAction = (value: string): value is HeroAction =>
  (HERO_ACTIONS as ReadonlyArray<string>).includes(value);

export const HERO_CFG = "INIT Init\nNEXT Next\nINVARIANT NeverOversold\n";

export const HERO_INVARIANT = "NeverOversold";

type Row = Readonly<{
  role: BilingualLineRole;
  tla: string;
  en: string;
  actionTag?: string;
  vars?: ReadonlyArray<string>;
  ruleName?: string;
}>;

const BUGGY_ROWS: ReadonlyArray<Row> = [
  { role: "header", tla: "---- MODULE LastTicket ----", en: "Model: LastTicket" },
  { role: "extends", tla: "EXTENDS Integers", en: "Uses: whole numbers (Integers)" },
  {
    role: "comment",
    tla: "\\* Two people try to buy the last concert ticket at the same time.",
    en: "// Two people try to buy the last concert ticket at the same time.",
  },
  {
    role: "variables",
    tla: "VARIABLES tickets, alice, bob",
    en: "State tracked: tickets, alice, bob",
    vars: ["tickets", "alice", "bob"],
  },
  { role: "blank", tla: "", en: "" },
  {
    role: "init",
    tla: 'Init == tickets = 1 /\\ alice = "browsing" /\\ bob = "browsing"',
    en: 'Start state: tickets = 1, alice = "browsing", bob = "browsing"',
    actionTag: "Init",
    vars: ["tickets", "alice", "bob"],
  },
  { role: "blank", tla: "", en: "" },
  { role: "action_header", tla: "AliceChecks ==", en: 'Step "AliceChecks":', actionTag: "AliceChecks" },
  { role: "guard", tla: '  /\\ alice = "browsing"', en: '  • only if alice is "browsing"', actionTag: "AliceChecks", vars: ["alice"] },
  { role: "guard", tla: "  /\\ tickets > 0", en: "  • only if tickets > 0", actionTag: "AliceChecks", vars: ["tickets"] },
  { role: "update", tla: "  /\\ alice' = \"buying\"", en: '  • next alice = "buying"', actionTag: "AliceChecks", vars: ["alice"] },
  {
    role: "frame",
    tla: "  /\\ UNCHANGED <<tickets, bob>>",
    en: "  • keep tickets and bob unchanged",
    actionTag: "AliceChecks",
    vars: ["tickets", "bob"],
  },
  { role: "blank", tla: "", en: "" },
  { role: "action_header", tla: "AliceBuys ==", en: 'Step "AliceBuys":', actionTag: "AliceBuys" },
  { role: "guard", tla: '  /\\ alice = "buying"', en: '  • only if alice is "buying"', actionTag: "AliceBuys", vars: ["alice"] },
  { role: "update", tla: "  /\\ tickets' = tickets - 1", en: "  • next tickets = tickets - 1", actionTag: "AliceBuys", vars: ["tickets"] },
  { role: "update", tla: "  /\\ alice' = \"done\"", en: '  • next alice = "done"', actionTag: "AliceBuys", vars: ["alice"] },
  { role: "frame", tla: "  /\\ UNCHANGED bob", en: "  • keep bob unchanged", actionTag: "AliceBuys", vars: ["bob"] },
  { role: "blank", tla: "", en: "" },
  { role: "action_header", tla: "BobChecks ==", en: 'Step "BobChecks":', actionTag: "BobChecks" },
  { role: "guard", tla: '  /\\ bob = "browsing"', en: '  • only if bob is "browsing"', actionTag: "BobChecks", vars: ["bob"] },
  { role: "guard", tla: "  /\\ tickets > 0", en: "  • only if tickets > 0", actionTag: "BobChecks", vars: ["tickets"] },
  { role: "update", tla: "  /\\ bob' = \"buying\"", en: '  • next bob = "buying"', actionTag: "BobChecks", vars: ["bob"] },
  {
    role: "frame",
    tla: "  /\\ UNCHANGED <<tickets, alice>>",
    en: "  • keep tickets and alice unchanged",
    actionTag: "BobChecks",
    vars: ["tickets", "alice"],
  },
  { role: "blank", tla: "", en: "" },
  { role: "action_header", tla: "BobBuys ==", en: 'Step "BobBuys":', actionTag: "BobBuys" },
  { role: "guard", tla: '  /\\ bob = "buying"', en: '  • only if bob is "buying"', actionTag: "BobBuys", vars: ["bob"] },
  { role: "update", tla: "  /\\ tickets' = tickets - 1", en: "  • next tickets = tickets - 1", actionTag: "BobBuys", vars: ["tickets"] },
  { role: "update", tla: "  /\\ bob' = \"done\"", en: '  • next bob = "done"', actionTag: "BobBuys", vars: ["bob"] },
  { role: "frame", tla: "  /\\ UNCHANGED alice", en: "  • keep alice unchanged", actionTag: "BobBuys", vars: ["alice"] },
  { role: "blank", tla: "", en: "" },
  {
    role: "next",
    tla: "Next == AliceChecks \\/ AliceBuys \\/ BobChecks \\/ BobBuys",
    en: "Allowed steps: AliceChecks, or AliceBuys, or BobChecks, or BobBuys",
  },
  { role: "blank", tla: "", en: "" },
  {
    role: "invariant",
    tla: "NeverOversold == tickets >= 0",
    en: 'Safety rule "NeverOversold": tickets >= 0 must always hold',
    ruleName: "NeverOversold",
    vars: ["tickets"],
  },
  { role: "footer", tla: "====", en: "End of model" },
];

/** BP: "Fixed spec adds `/\ tickets > 0` after line 15 and after line 27". */
const FIX_AFTER_LINES: ReadonlyArray<readonly [line: number, action: HeroAction]> = [
  [15, "AliceBuys"],
  [27, "BobBuys"],
];

const fixGuard = (actionTag: HeroAction): Row => ({
  role: "guard",
  tla: "  /\\ tickets > 0",
  en: "  • only if tickets > 0",
  actionTag,
  vars: ["tickets"],
});

const FIXED_ROWS: ReadonlyArray<Row> = BUGGY_ROWS.flatMap((row, index) => {
  const fix = FIX_AFTER_LINES.find(([line]) => line === index + 1);
  return fix === undefined ? [row] : [row, fixGuard(fix[1])];
});

const toLines = (rows: ReadonlyArray<Row>): ReadonlyArray<BilingualLine> =>
  rows.map((row, index) => ({ line: index + 1, ...row }));

export const HERO_SPEC: BilingualSpec = {
  id: "hero-last-ticket",
  moduleName: "LastTicket",
  title: "LastTicket.tla",
  summary: "Two buyers race for the last concert ticket. Without a guard on the buy step, both can pay and the counter goes to -1.",
  lines: toLines(BUGGY_ROWS),
  cfg: HERO_CFG,
  checkOptions: { deadlock: false },
};

export const HERO_FIXED_SPEC: BilingualSpec = {
  id: "hero-last-ticket-fixed",
  moduleName: "LastTicket",
  title: "LastTicket.tla",
  summary: "The same model with `tickets > 0` guarding both buy steps: tiger-tla proves NeverOversold over every interleaving.",
  lines: toLines(FIXED_ROWS),
  cfg: HERO_CFG,
  checkOptions: { deadlock: false },
};

/** TLA+ source text of a spec (the exact string sent to tiger-tla.wasm). */
export const specSource = (spec: BilingualSpec): string => spec.lines.map((line) => line.tla).join("\n");
