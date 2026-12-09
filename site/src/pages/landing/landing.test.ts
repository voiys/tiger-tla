/**
 * Landing page (P-02) pure modules:
 *  - heroSpec: HERO_SPEC / HERO_FIXED_SPEC line tables (BP §4 HERO SPEC),
 *  - sim: the toy's step semantics and the NeverOversold check,
 *  - wasmResult: `summarizeCheck` against the REAL public/tiger-tla.wasm,
 *  - bench: /stats.json parsing, dynamic ranking and malformed-input rejection.
 * index.ts is not imported (it pulls CSS and the DOM runtime).
 */
import { beforeAll, describe, expect, test } from "bun:test";
import * as Schema from "effect/Schema";

import type { WasmCheckRequest, WasmCheckResult } from "../../contracts.ts";
import { RIVAL_ROWS, StatsSchema, parseMegabytes, parseSeconds, rankBench, tigerRowFrom, type BenchRow } from "./bench.ts";
import { HERO_ACTIONS, HERO_CFG, HERO_FIXED_SPEC, HERO_INVARIANT, HERO_SPEC, specSource } from "./heroSpec.ts";
import { INITIAL_STATE, buyerStage, isBuyer, stateKey, step, violatesNeverOversold, type TicketState } from "./sim.ts";
import { summarizeCheck } from "./wasmResult.ts";

// ---------------------------------------------------------------------------
// Real wasm, driven exactly like public/worker.js.
// ---------------------------------------------------------------------------

const FLAG_NO_DEADLOCK = 4;
const FLAG_GRAPH = 32;

interface WasmExports {
  readonly memory: WebAssembly.Memory;
  readonly wasm_alloc: (len: number) => number;
  readonly wasm_free: (ptr: number, len: number) => void;
  readonly wasm_check: (tla: number, tlaLen: number, cfg: number, cfgLen: number, flags: number) => number;
  readonly wasm_result_len: () => number;
}

let wasm: WasmExports;
const encoder = new TextEncoder();
const decoder = new TextDecoder();

const alloc = (bytes: Uint8Array): number => {
  if (bytes.length === 0) return 0;
  const ptr = wasm.wasm_alloc(bytes.length);
  new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
  return ptr;
};

const check = (req: WasmCheckRequest): WasmCheckResult => {
  const tla = encoder.encode(req.tla);
  const cfg = encoder.encode(req.cfg);
  const tlaPtr = alloc(tla);
  const cfgPtr = alloc(cfg);
  let flags = 0;
  if (!req.deadlock) flags |= FLAG_NO_DEADLOCK;
  if (req.graph !== false) flags |= FLAG_GRAPH;
  try {
    const resPtr = wasm.wasm_check(tlaPtr, tla.length, cfgPtr, cfg.length, flags);
    const resLen = wasm.wasm_result_len();
    const text = decoder.decode(new Uint8Array(wasm.memory.buffer, resPtr, resLen).slice());
    wasm.wasm_free(resPtr, resLen);
    return { ...(JSON.parse(text) as Omit<WasmCheckResult, "elapsed_ms">), elapsed_ms: 0 };
  } finally {
    if (tlaPtr !== 0) wasm.wasm_free(tlaPtr, tla.length);
    if (cfgPtr !== 0) wasm.wasm_free(cfgPtr, cfg.length);
  }
};

const checkSpec = (fixed: boolean): WasmCheckResult => {
  const spec = fixed ? HERO_FIXED_SPEC : HERO_SPEC;
  return check({ tla: specSource(spec), cfg: spec.cfg, deadlock: spec.checkOptions.deadlock, graph: true });
};

beforeAll(async () => {
  const bytes = await Bun.file(new URL("../../../public/tiger-tla.wasm", import.meta.url)).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  wasm = instance.exports as unknown as WasmExports;
});

// ---------------------------------------------------------------------------
// heroSpec
// ---------------------------------------------------------------------------

describe("heroSpec", () => {
  test("HERO_SPEC is the 35-line buggy model, numbered 1..35", () => {
    expect(HERO_SPEC.lines).toHaveLength(35);
    HERO_SPEC.lines.forEach((line, index) => expect(line.line).toBe(index + 1));
    expect(specSource(HERO_SPEC).split("\n")).toHaveLength(35);
  });

  test("HERO_FIXED_SPEC adds exactly two `tickets > 0` guards (37 lines)", () => {
    expect(HERO_FIXED_SPEC.lines).toHaveLength(37);
    HERO_FIXED_SPEC.lines.forEach((line, index) => expect(line.line).toBe(index + 1));
    expect(specSource(HERO_FIXED_SPEC).split("\n")).toHaveLength(37);
    const guards = (spec: typeof HERO_SPEC): number => spec.lines.filter((line) => line.tla.trim() === "/\\ tickets > 0").length;
    expect(guards(HERO_FIXED_SPEC) - guards(HERO_SPEC)).toBe(2);
    const added = HERO_FIXED_SPEC.lines.filter(
      (line) => line.tla.trim() === "/\\ tickets > 0" && (line.actionTag === "AliceBuys" || line.actionTag === "BobBuys"),
    );
    expect(added.map((line) => line.actionTag).sort()).toEqual(["AliceBuys", "BobBuys"]);
  });

  test("every line has 1:1 tla/en parity (blank iff blank, same action tag)", () => {
    for (const spec of [HERO_SPEC, HERO_FIXED_SPEC]) {
      for (const line of spec.lines) {
        expect(line.tla.trim() === "").toBe(line.en.trim() === "");
        expect(line.tla.includes("\n")).toBe(false);
        expect(line.en.includes("\n")).toBe(false);
        if (line.role === "blank") expect(line.tla).toBe("");
      }
    }
  });

  test("every hero action has a header line and the invariant line exists", () => {
    for (const action of HERO_ACTIONS) {
      expect(HERO_SPEC.lines.some((line) => line.role === "action_header" && line.actionTag === action)).toBe(true);
    }
    expect(specSource(HERO_SPEC)).toContain(`${HERO_INVARIANT} ==`);
    expect(HERO_SPEC.cfg).toBe(HERO_CFG);
    expect(HERO_CFG).toContain(`INVARIANT ${HERO_INVARIANT}`);
  });
});

// ---------------------------------------------------------------------------
// sim
// ---------------------------------------------------------------------------

const run = (actions: ReadonlyArray<(typeof HERO_ACTIONS)[number]>, fixed: boolean): TicketState => {
  let state = INITIAL_STATE;
  for (const action of actions) {
    const result = step(state, action, fixed);
    if (!result.enabled) throw new Error(`${action} blocked: ${result.reason}`);
    state = result.next;
  }
  return state;
};

describe("sim", () => {
  test("initial state and key", () => {
    expect(INITIAL_STATE).toEqual({ tickets: 1, alice: "browsing", bob: "browsing" });
    expect(stateKey(INITIAL_STATE)).toBe("browsing|browsing|1");
  });

  test("transitions report the variables they change", () => {
    const checks = step(INITIAL_STATE, "AliceChecks", false);
    expect(checks).toEqual({ enabled: true, next: { tickets: 1, alice: "buying", bob: "browsing" }, changedVars: ["alice"] });
    if (!checks.enabled) throw new Error("unreachable");
    const buys = step(checks.next, "AliceBuys", false);
    expect(buys).toEqual({ enabled: true, next: { tickets: 0, alice: "done", bob: "browsing" }, changedVars: ["tickets", "alice"] });
  });

  test("guards block steps with the spec's plain-English reason", () => {
    expect(step(INITIAL_STATE, "AliceBuys", false)).toEqual({ enabled: false, reason: 'only if alice is "buying"' });
    expect(step(INITIAL_STATE, "BobBuys", true)).toEqual({ enabled: false, reason: 'only if bob is "buying"' });
    const sold = run(["AliceChecks", "AliceBuys"], false);
    expect(step(sold, "BobChecks", false)).toEqual({ enabled: false, reason: "only if tickets > 0" });
    expect(step(sold, "AliceChecks", false)).toEqual({ enabled: false, reason: 'only if alice is "browsing"' });
  });

  test("the race oversells the buggy spec and is blocked by the fix", () => {
    const race = run(["AliceChecks", "BobChecks", "AliceBuys", "BobBuys"], false);
    expect(race).toEqual({ tickets: -1, alice: "done", bob: "done" });
    expect(violatesNeverOversold(race)).toBe(true);

    const fixedMid = run(["AliceChecks", "BobChecks", "AliceBuys"], true);
    expect(step(fixedMid, "BobBuys", true)).toEqual({ enabled: false, reason: "only if tickets > 0" });
    expect(step(fixedMid, "BobBuys", false).enabled).toBe(true);
  });

  test("violatesNeverOversold, buyerStage, isBuyer", () => {
    expect(violatesNeverOversold({ ...INITIAL_STATE, tickets: 0 })).toBe(false);
    expect(violatesNeverOversold({ ...INITIAL_STATE, tickets: -1 })).toBe(true);
    expect([buyerStage("browsing"), buyerStage("buying"), buyerStage("done")]).toEqual([0, 1, 2]);
    expect(isBuyer("buying")).toBe(true);
    expect(isBuyer("sold")).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// wasmResult.summarizeCheck on the real wasm
// ---------------------------------------------------------------------------

describe("summarizeCheck (real tiger-tla.wasm)", () => {
  test("HERO_SPEC: exit 12, NeverOversold violated, 9 distinct states, a counterexample to tickets = -1", () => {
    const outcome = summarizeCheck(checkSpec(false), false);
    if (!outcome.ok) throw new Error(outcome.error);
    const { check: summary } = outcome;
    expect(summary.fixed).toBe(false);
    expect(summary.status).toBe("invariant");
    expect(summary.exitCode).toBe(12);
    expect(summary.violatedName).toBe("NeverOversold");
    expect(summary.distinct).toBe(9);
    expect(summary.nodes).toHaveLength(9);
    expect(summary.nodes[0]?.state).toEqual(INITIAL_STATE);
    expect(summary.nodes.filter((node) => violatesNeverOversold(node.state))).toHaveLength(1);

    const trace = summary.trace;
    expect(trace.length).toBeGreaterThan(1);
    expect(trace[0]?.action).toBeNull();
    expect(trace[0]?.state).toEqual(INITIAL_STATE);
    expect(violatesNeverOversold(trace[trace.length - 1]!.state)).toBe(true);
    // The trace replays through the toy's own semantics.
    const replayed = run(trace.slice(1).map((entry) => entry.action!), false);
    expect(replayed).toEqual(trace[trace.length - 1]!.state);
  });

  test("HERO_FIXED_SPEC: exit 0, 8 distinct states, no trace", () => {
    const outcome = summarizeCheck(checkSpec(true), true);
    if (!outcome.ok) throw new Error(outcome.error);
    expect(outcome.check.fixed).toBe(true);
    expect(outcome.check.status).toBe("ok");
    expect(outcome.check.exitCode).toBe(0);
    expect(outcome.check.distinct).toBe(8);
    expect(outcome.check.nodes).toHaveLength(8);
    expect(outcome.check.trace).toEqual([]);
    expect(outcome.check.nodes.some((node) => violatesNeverOversold(node.state))).toBe(false);
  });

  test("every graph edge agrees with the toy's step function", () => {
    for (const fixed of [false, true]) {
      const outcome = summarizeCheck(checkSpec(fixed), fixed);
      if (!outcome.ok) throw new Error(outcome.error);
      const { nodes, edges } = outcome.check;
      expect(edges.length).toBeGreaterThan(0);
      for (const edge of edges) {
        const from = nodes[edge.from]!.state;
        const result = step(from, edge.action, fixed);
        if (!result.enabled) throw new Error(`${edge.action} disabled in toy but present in wasm graph`);
        expect(result.next).toEqual(nodes[edge.to]!.state);
      }
    }
  });

  test("parse errors from the wasm become an error string", () => {
    const result = check({ tla: "---- MODULE Broken ----\nVARIABLES x\nInit == x = \n====", cfg: HERO_CFG, deadlock: false, graph: true });
    const outcome = summarizeCheck(result, false);
    expect(outcome.ok).toBe(false);
    if (outcome.ok) return;
    expect(outcome.error).toContain("tiger-tla.wasm returned");
  });

  test("missing or inconsistent graph data is rejected, never guessed", () => {
    const good = checkSpec(false);
    const noGraph = summarizeCheck({ ...good, graph: undefined }, false);
    expect(noGraph).toEqual({ ok: false, error: "tiger-tla.wasm returned no state graph (graph/states_text missing)." });

    const mismatch = summarizeCheck({ ...good, states_text: good.states_text?.slice(1) }, false);
    expect(mismatch.ok).toBe(false);
    if (!mismatch.ok) expect(mismatch.error).toContain("state graph mismatch");

    const noCounts = summarizeCheck({ ...good, distinct: undefined }, false);
    expect(noCounts).toEqual({ ok: false, error: "tiger-tla.wasm result is missing distinct/generated/depth." });

    const badState = summarizeCheck({ ...good, states_text: good.states_text?.map((text, i) => (i === 0 ? "/\\ alice = 7" : text)) }, false);
    expect(badState.ok).toBe(false);
    if (!badState.ok) expect(badState.error).toContain("could not read state 1");

    const badTrace = summarizeCheck({ ...good, trace_text: "not a trace" }, false);
    expect(badTrace).toEqual({ ok: false, error: "could not read the counterexample trace from tiger-tla.wasm." });
  });
});

// ---------------------------------------------------------------------------
// bench
// ---------------------------------------------------------------------------

const decodeStats = Schema.decodeUnknownSync(StatsSchema);

describe("bench", () => {
  test("public/stats.json decodes and yields the tiger row", async () => {
    const raw: unknown = await Bun.file(new URL("../../../public/stats.json", import.meta.url)).json();
    const stats = decodeStats(raw);
    const row = tigerRowFrom(stats);
    if (typeof row === "string") throw new Error(row);
    expect(row.isTiger).toBe(true);
    expect(row.seconds).toBe(parseSeconds(stats.suite2_total)!);
    expect(row.megabytes).toBe(parseMegabytes(stats.peak_ram)!);
  });

  test("duration and size parsing", () => {
    expect(parseSeconds("4.49 s")).toBe(4.49);
    expect(parseSeconds("85.7 ms")).toBeCloseTo(0.0857, 10);
    expect(parseSeconds("1,204.5 s")).toBe(1204.5);
    expect(parseSeconds("fast")).toBeNull();
    expect(parseSeconds("4.49")).toBeNull();
    expect(parseMegabytes("227 MB")).toBe(227);
    expect(parseMegabytes("1.16 GB")).toBe(1160);
    expect(parseMegabytes("227")).toBeNull();
    expect(parseMegabytes("lots MB")).toBeNull();
  });

  test("malformed stats are rejected", () => {
    expect(() => decodeStats({ release: "v0.9.0" })).toThrow();
    expect(() => decodeStats({ release: 1, speedup_vs_tlc: "x", quick_suite: "x", suite2_total: "x", peak_ram: "x" })).toThrow();
    expect(() => decodeStats(JSON.parse("[]"))).toThrow();
    expect(() => JSON.parse("{ not json")).toThrow();
    const base = { release: "v0", speedup_vs_tlc: "1×", quick_suite: "1 s", suite2_total: "4.49 s", peak_ram: "227 MB" };
    expect(tigerRowFrom({ ...base, suite2_total: "soon" })).toBe('stats.json suite2_total is not a duration: "soon"');
    expect(tigerRowFrom({ ...base, peak_ram: "small" })).toBe('stats.json peak_ram is not a size: "small"');
  });

  const tiger = (seconds: number, megabytes: number): BenchRow => ({ name: "tiger-tla", seconds, megabytes, warmCache: false, isTiger: true });

  test("ranks are computed from the numbers", () => {
    const current = rankBench(tiger(4.49, 227));
    expect(current.rows).toHaveLength(RIVAL_ROWS.length + 1);
    expect(current.rows.map((row) => row.seconds)).toEqual([...current.rows.map((row) => row.seconds)].sort((a, b) => a - b));
    expect(current.speedRank).toBe(2); // warpspec-warm (AOT cache) is faster
    expect(current.instantSpeedRank).toBe(1);
    expect(current.ramRank).toBe(1);
    expect(current.maxSeconds).toBe(29.3476);
    expect(current.maxMegabytes).toBe(1893.2);

    const fastest = rankBench(tiger(1, 100));
    expect([fastest.speedRank, fastest.instantSpeedRank, fastest.ramRank]).toEqual([1, 1, 1]);

    const slow = rankBench(tiger(20, 1000));
    expect([slow.speedRank, slow.instantSpeedRank, slow.ramRank]).toEqual([4, 3, 4]);
  });
});
