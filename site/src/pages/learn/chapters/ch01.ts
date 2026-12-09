/**
 * Chapter 1 — States & Transitions (TrafficLight). DOM-free at module scope:
 * the Edge Worker imports this through LEARN_CHAPTERS.
 */
import type { LearnChapterDef } from "../../../contracts.ts";
import { defineSpec, specTla, unquote, type SpecHead, type SpecRow } from "../engine/spec.ts";
import { allStates, allTransitions, checkerSummary, hasCompleteGraph, reachableStates, verdict } from "../engine/verify.ts";
import { mountTrafficLightToy } from "../toys/ch01-traffic-light.ts";

const r = String.raw;
const CFG = "INIT Init\nNEXT Next\n";

const head = (id: string, title: string, summary: string): SpecHead => ({
  id,
  moduleName: "TrafficLight",
  title,
  summary,
  cfg: CFG,
  checkOptions: { deadlock: true },
});

const rows = (line9: SpecRow): ReadonlyArray<SpecRow> => [
  ["header", r`---- MODULE TrafficLight ----`, r`Model: TrafficLight`],
  ["comment", r`\* A single road signal should cycle green -> yellow -> red -> green.`, r`// A single road signal should cycle green -> yellow -> red -> green.`],
  ["variables", r`VARIABLES light`, r`State tracked: light`, { vars: ["light"] }],
  ["blank", "", ""],
  ["init", r`Init ==`, r`Start state:`, { action: "Init", vars: ["light"] }],
  ["init", r`  light = "green"`, r`  • light starts as "green"`, { action: "Init", vars: ["light"] }],
  ["blank", "", ""],
  ["action_header", r`Next ==`, r`Allowed step (Next):`, { action: "Next" }],
  line9,
  ["update", r`  ELSE IF light = "yellow" THEN light' = "red"`, r`  • else if light is "yellow", next light = "red"`, { action: "Next", vars: ["light"] }],
  ["update", r`  ELSE light' = "green"`, r`  • otherwise, next light = "green"`, { action: "Next", vars: ["light"] }],
  ["footer", r`====`, r`End of model`],
];

const starterSpec = defineSpec(
  head("ch01-traffic-light-starter", "TrafficLight.tla", "A signal whose Next relation skips yellow entirely."),
  rows(["update", r`  IF light = "green" THEN light' = "red"`, r`  • if light is "green", next light = "red"`, { action: "Next", vars: ["light"] }]),
);

const fixedSpec = defineSpec(
  head("ch01-traffic-light-fixed", "TrafficLight.tla (fixed)", "A full green → yellow → red → green cycle."),
  rows(["update", r`  IF light = "green" THEN light' = "yellow"`, r`  • if light is "green", next light = "yellow"`, { action: "Next", vars: ["light"] }]),
);

export const CHAPTER_01: LearnChapterDef = {
  index: 1,
  slug: "01-states",
  title: "States & Transitions",
  subtitle: "A spec is a set of snapshots and the rule for moving between them.",
  estimatedMinutes: 12,
  toyName: "Traffic Light Signal",
  prerequisites: [],
  conceptsIntroduced: ["MODULE … ====", "VARIABLES", "Init", "= (equality)", "priming x'", "Next", "IF / THEN / ELSE"],
  directAnswerLead:
    "A TLA+ specification describes a system as a sequence of states. Init says which states you may start in, and Next relates each state to the states that may follow it. A primed variable like light' is the value in the next state, so Next is a constraint between two snapshots rather than an assignment.",
  narrativeSections: [
    {
      heading: "A state is one snapshot",
      paragraphs: [
        "A state assigns a value to every variable the module declares. TrafficLight declares one variable, light, so each state is just its color: light = \"green\", light = \"yellow\" or light = \"red\".",
        "Init is a formula that is true of the starting states. Here only one state satisfies it: light = \"green\".",
      ],
    },
    {
      heading: "Next relates now to next",
      paragraphs: [
        "Next is a formula over two states at once. Unprimed light is the color now; primed light' is the color in the very next state. A step from s to t is allowed exactly when Next is true with light read from s and light' read from t.",
        "tiger-tla starts from every Init state and keeps applying Next until no new states appear. Every state it reaches is a state your system can really be in.",
      ],
      callout: {
        kind: "pitfall",
        text: "light' = \"red\" is not an assignment. It says the next snapshot has light equal to \"red\". Read = as equality everywhere in TLA+, including after a prime.",
      },
    },
    {
      heading: "The bug: yellow is unreachable",
      paragraphs: [
        "Line 9 sends green straight to red. Yellow is mentioned on line 10, but no reachable state ever has light = \"yellow\", so that branch never fires. The checker reports only 2 distinct states instead of 3.",
        "Fix the green branch so the full green → yellow → red → green cycle appears in the state graph.",
      ],
      callout: { kind: "tip", text: "Click the Next line in the spec (or pull the lever on the signal) to step through the reachable states one at a time." },
    },
  ],
  prediction: {
    prompt: "In the starter spec, the signal starts on \"green\". If you press Tick once, which color lights up?",
    options: [
      { id: "yellow", label: "\"yellow\"", correct: false, explanation: "Look at line 9: \"green\" jumps straight to \"red\", skipping yellow." },
      { id: "red", label: "\"red\"", correct: true, explanation: "Correct. That's the bug you're about to fix." },
      { id: "green", label: "\"green\"", correct: false, explanation: "The first IF branch triggers because light = \"green\", so the color has to change." },
    ],
  },
  starterSpec,
  fixedSpec,
  challenge: {
    goal: "Fix Next so \"green\" transitions to \"yellow\" instead of skipping straight to \"red\", creating a full 3-state cycle (green → yellow → red → green).",
    hint: "Only line 9 needs to change: which color should follow green?",
    solutionTla: specTla(fixedSpec),
    solutionCfg: CFG,
    verify: (res) => {
      const states = allStates(res);
      const light = (index: number | undefined): string => (index === undefined ? "" : unquote(states[index]?.light));
      const init = res.graph?.init_indices ?? [];
      const reach = reachableStates(res);
      const colors = new Set([...reach].map((index) => light(index)));
      const steps = new Set(allTransitions(res).filter(([from]) => reach.has(from)).map(([from, to]) => `${light(from)} → ${light(to)}`));
      const cycle = ["green → yellow", "yellow → red", "red → green"];
      return verdict(
        [
          !hasCompleteGraph(res) && `${checkerSummary(res)} Fix the spec, then press Check again.`,
          (init.length !== 1 || light(init[0]) !== "green") && 'The signal must start on "green", and only there.',
          (reach.size !== 3 || colors.size !== 3 || !["green", "yellow", "red"].every((color) => colors.has(color))) &&
            `Exactly green, yellow and red should be reachable. The checker reached ${reach.size} state${reach.size === 1 ? "" : "s"}: ${[...colors].join(", ") || "none"}.`,
          (steps.size !== 3 || !cycle.every((step) => steps.has(step))) &&
            `Next should cycle green → yellow → red → green and nothing else. Found: ${[...steps].join(", ") || "no steps"}.`,
        ],
        "Verified: the signal cycles green → yellow → red → green through all 3 states.",
      );
    },
  },
  relatedPresetIds: ["traffic-light", "light-switch", "turnstile"],
  cliBridgeCommand: "ttla -workers auto TrafficLight.tla",
  mountToy: mountTrafficLightToy,
};
