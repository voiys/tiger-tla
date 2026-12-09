/**
 * P-03b gate for Learn Chapters 5–8: line-lock invariants, real-WASM results
 * for every starter/fixed spec, challenge.verify on both (plus adversarial
 * bypass attempts), toy state parsers against real `states_text`, related
 * preset ids, and the Ch 8 conformance presets (whose exit codes were checked
 * against the native tiger-tla 0.9.0 CLI). Runs with zero DOM globals, which
 * also proves every Ch 5–8 module imports without touching the DOM.
 */
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import type { LearnChapterDef, WasmCheckResult } from "../../../contracts.ts";
import { CHAPTERS_PART2 } from "../chapters/part2.ts";
import { diningFromValues } from "./ch05-dining.ts";
import { schedFromValues } from "./ch06-scheduler.ts";
import { tpcFromValues } from "./ch07-two-phase.ts";
import { TRACE_PRESETS, atmFromValues, replayTrace } from "./ch08-conform.ts";
import {
  definitionBody,
  parseSetValue,
  parseTuple,
  specSource,
  splitPlusCal,
  stripTlaComments,
} from "./ch05to08-kit.ts";
import { parseStateText } from "../engine/spec.ts";

interface WasmExports {
  readonly memory: WebAssembly.Memory;
  readonly wasm_alloc: (len: number) => number;
  readonly wasm_free: (ptr: number, len: number) => void;
  readonly wasm_result_len: () => number;
  readonly wasm_check: (tp: number, tl: number, cp: number, cl: number, flags: number) => number;
  readonly wasm_pcal_translate: (sp: number, sl: number) => number;
}

const FLAG_NO_DEADLOCK = 4;
const FLAG_GRAPH = 32;

const loadWasm = async (): Promise<(tla: string, cfg: string, deadlock: boolean) => WasmCheckResult> => {
  const bytes = readFileSync(join(import.meta.dir, "../../../../public/tiger-tla.wasm"));
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const w = instance.exports as unknown as WasmExports;
  const enc = new TextEncoder();
  const dec = new TextDecoder();
  const put = (b: Uint8Array): number => {
    if (b.length === 0) return 0;
    const p = w.wasm_alloc(b.length);
    new Uint8Array(w.memory.buffer, p, b.length).set(b);
    return p;
  };
  const take = (p: number): string => {
    const n = w.wasm_result_len();
    if (p === 0 || n === 0) return "";
    const copy = new Uint8Array(w.memory.buffer, p, n).slice();
    w.wasm_free(p, n);
    return dec.decode(copy);
  };
  return (tla, cfg, deadlock) => {
    let src = tla;
    let translated = false;
    if (/--(?:fair\s+)?algorithm\b/.test(src)) {
      const b = enc.encode(src);
      const p = put(b);
      const out = take(w.wasm_pcal_translate(p, b.length));
      w.wasm_free(p, b.length);
      if (out.startsWith("{")) return { ...(JSON.parse(out) as WasmCheckResult), elapsed_ms: 0 };
      src = out;
      translated = true;
    }
    const tb = enc.encode(src);
    const cb = enc.encode(cfg);
    const tp = put(tb);
    const cp = put(cb);
    const out = take(w.wasm_check(tp, tb.length, cp, cb.length, (deadlock ? 0 : FLAG_NO_DEADLOCK) | FLAG_GRAPH));
    w.wasm_free(tp, tb.length);
    w.wasm_free(cp, cb.length);
    return { ...(JSON.parse(out) as WasmCheckResult), elapsed_ms: 0, translated_pluscal: translated };
  };
};

const EXPECTED: Readonly<Record<number, { starter: Partial<WasmCheckResult>; fixed: Partial<WasmCheckResult> }>> = {
  5: {
    starter: { status: "deadlock", exit_code: 11, distinct: 14, generated: 27, depth: 4 },
    fixed: { status: "ok", exit_code: 0, distinct: 12, generated: 23, depth: 4 },
  },
  6: {
    starter: { status: "property", exit_code: 13, violated_name: "NoStarvation", distinct: 8, generated: 15, depth: 4 },
    fixed: { status: "ok", exit_code: 0, distinct: 8, generated: 15, depth: 4 },
  },
  7: {
    starter: { status: "invariant", exit_code: 12, violated_name: "Consistent", distinct: 158, generated: 457, depth: 6 },
    fixed: { status: "ok", exit_code: 0, distinct: 288, generated: 1146, depth: 11 },
  },
  8: {
    starter: { status: "invariant", exit_code: 12, violated_name: "NoOverdraft", distinct: 10, generated: 13, depth: 5 },
    fixed: { status: "ok", exit_code: 0, distinct: 4, generated: 6, depth: 3 },
  },
};

describe("CHAPTERS_PART2", () => {
  test("exports chapters 5–8 in order", () => {
    expect(CHAPTERS_PART2.map((c) => c.slug)).toEqual(["05-deadlock", "06-liveness", "07-protocols", "08-closing-the-loop"]);
    expect(CHAPTERS_PART2.map((c) => c.index)).toEqual([5, 6, 7, 8]);
  });

  test("every spec is strictly 1:1 line-locked", () => {
    for (const chapter of CHAPTERS_PART2) {
      for (const spec of [chapter.starterSpec, chapter.fixedSpec]) {
        expect(spec.lines.length).toBeGreaterThan(0);
        expect(spec.lines.every((line, idx) => line.line === idx + 1)).toBe(true);
        expect(specSource(spec).split("\n").length).toBe(spec.lines.length);
        expect(spec.lines.every((line) => !line.tla.includes("\n") && !line.en.includes("\n"))).toBe(true);
        expect(spec.lines.every((line) => (line.tla === "") === (line.en === ""))).toBe(true);
      }
      expect(chapter.fixedSpec.lines.length).toBe(chapter.starterSpec.lines.length);
      expect(chapter.challenge.solutionTla).toBe(specSource(chapter.fixedSpec));
      expect(chapter.prediction.options.filter((o) => o.correct).length).toBe(1);
    }
  });

  test("prerequisites never point forward", () => {
    for (const chapter of CHAPTERS_PART2) {
      for (const prereq of chapter.prerequisites) expect(Number.parseInt(prereq, 10)).toBeLessThan(chapter.index);
    }
  });

  test("real WASM: starters fail as specified, fixes pass, verify() agrees", async () => {
    const check = await loadWasm();
    for (const chapter of CHAPTERS_PART2) {
      const expected = EXPECTED[chapter.index];
      if (expected === undefined) throw new Error(`no expectation for chapter ${chapter.index}`);
      for (const [kind, spec] of [
        ["starter", chapter.starterSpec],
        ["fixed", chapter.fixedSpec],
      ] as const) {
        const tla = specSource(spec);
        const result = check(tla, spec.cfg, spec.checkOptions.deadlock);
        expect(result).toMatchObject(expected[kind]);
        expect(chapter.challenge.verify(result, tla, spec.cfg).passed).toBe(kind === "fixed");
      }
    }
  });
});

const chapter = (index: number): LearnChapterDef => {
  const found = CHAPTERS_PART2.find((c) => c.index === index);
  if (found === undefined) throw new Error(`missing chapter ${index}`);
  return found;
};

/** Replaces exactly one occurrence (fails loudly when the anchor drifted). */
const swap = (text: string, from: string, to: string): string => {
  const at = text.indexOf(from);
  if (at === -1 || text.indexOf(from, at + 1) !== -1) throw new Error(`anchor not unique: ${from}`);
  return text.slice(0, at) + to + text.slice(at + from.length);
};

interface Attempt {
  readonly name: string;
  readonly chapter: number;
  readonly base: "starter" | "fixed";
  readonly tla?: (tla: string) => string;
  readonly cfg?: (cfg: string) => string;
  readonly passed: boolean;
  /** Substring the feedback must contain. */
  readonly says?: string;
}

const ATTEMPTS: ReadonlyArray<Attempt> = [
  // Ch 5 — deadlock
  { name: "CHECK_DEADLOCK FALSE in cfg", chapter: 5, base: "starter", cfg: (c) => `${c}CHECK_DEADLOCK FALSE\n`, passed: false, says: "CHECK_DEADLOCK" },
  {
    name: "UNCHANGED stutter in Next",
    chapter: 5,
    base: "starter",
    tla: (t) => swap(t, "ReleaseBoth(s)\n", "ReleaseBoth(s) \\/ UNCHANGED <<state, probe>>\n"),
    passed: false,
  },
  {
    name: "primed stutter in Next",
    chapter: 5,
    base: "starter",
    tla: (t) => swap(t, "\\/ ReleaseBoth(s)\n", "\\/ ReleaseBoth(s) \\/ (state' = state /\\ probe' = probe)\n"),
    passed: false,
  },
  {
    name: "second-probe guard only in a comment",
    chapter: 5,
    base: "starter",
    tla: (t) => swap(t, "  /\\ probe[Second(s)] = Free\n", "  /\\ TRUE \\* probe[Second(s)] = Free\n"),
    passed: false,
  },
  {
    name: "fix written only inside a block comment",
    chapter: 5,
    base: "starter",
    tla: (t) => `${t}\n(* First(s) == IF s < (s + 1) % 3 THEN s ELSE (s + 1) % 3 *)`,
    passed: false,
  },
  { name: "fixed spec with an extra comment", chapter: 5, base: "fixed", tla: (t) => `\\* ordered probes\n${t}`, passed: true },
  // Ch 6 — liveness
  { name: "SF_vars only in a comment", chapter: 6, base: "starter", tla: (t) => `${t}\n\\* SF_vars(Enter(w))`, passed: false },
  { name: "SF_vars(Next)", chapter: 6, base: "starter", tla: (t) => swap(t, "WF_vars(Next)", "SF_vars(Next)"), passed: false },
  {
    name: "NoStarvation weakened to ~> TRUE",
    chapter: 6,
    base: "starter",
    tla: (t) => swap(t, '~> status[w] = "running"', "~> TRUE"),
    passed: false,
    says: "NoStarvation",
  },
  {
    name: "NoStarvation weakened to TRUE (with SF text in a comment)",
    chapter: 6,
    base: "starter",
    tla: (t) => `${swap(t, 'status[w] = "waiting" ~> status[w] = "running"', "TRUE")}\n(* SF_vars(Enter(w)) *)`,
    passed: false,
  },
  { name: "PROPERTY dropped from cfg", chapter: 6, base: "fixed", cfg: () => "SPECIFICATION Spec\n", passed: false, says: "PROPERTY" },
  // Ch 7 — two-phase commit
  { name: "RMs = prepared", chapter: 7, base: "starter", tla: (t) => swap(t, "prepared # {}", "RMs = prepared"), passed: true },
  {
    name: "\\A r \\in RMs : r \\in prepared",
    chapter: 7,
    base: "starter",
    tla: (t) => swap(t, "prepared # {}", "\\A r \\in RMs : r \\in prepared"),
    passed: true,
  },
  { name: "RMs \\subseteq prepared", chapter: 7, base: "starter", tla: (t) => swap(t, "prepared # {}", "RMs \\subseteq prepared"), passed: true },
  {
    name: "unanimous guard but Commit disabled",
    chapter: 7,
    base: "starter",
    tla: (t) => swap(t, "prepared # {}", "prepared = RMs /\\ FALSE"),
    passed: false,
  },
  {
    name: "Consistent weakened to TRUE",
    chapter: 7,
    base: "starter",
    tla: (t) => t.replace(/ {2}\\A r1, r2 .*\n/, "  TRUE\n"),
    passed: false,
    says: "Consistent",
  },
  { name: "parse error is reported as such", chapter: 7, base: "starter", tla: (t) => swap(t, "Commit ==", "Commit == (("), passed: false, says: "Parse error" },
  // Ch 8 — PlusCal
  {
    name: "NoOverdraft weakened",
    chapter: 8,
    base: "starter",
    tla: (t) => swap(t, "NoOverdraft == balance >= 0", "NoOverdraft == balance >= -10"),
    passed: false,
    says: "NoOverdraft",
  },
  { name: "balance raised to 20", chapter: 8, base: "starter", tla: (t) => swap(t, "balance = 10", "balance = 20"), passed: false },
  { name: "amt lowered to 3", chapter: 8, base: "starter", tla: (t) => swap(t, "amt = 7", "amt = 3"), passed: false },
  {
    name: "deduct body removed",
    chapter: 8,
    base: "starter",
    tla: (t) => swap(t, "deduct: balance := balance - amt;", "deduct: skip; \\* balance := balance - amt;"),
    passed: false,
  },
  { name: "INVARIANT dropped from cfg", chapter: 8, base: "fixed", cfg: () => "SPECIFICATION Spec\nCHECK_DEADLOCK FALSE\n", passed: false },
  {
    name: "PlusCal parse error is reported as such",
    chapter: 8,
    base: "starter",
    tla: (t) => swap(t, "process (ATM", "process ((ATM"),
    passed: false,
    says: "Parse error",
  },
  {
    name: "fixed algorithm with a comment inside",
    chapter: 8,
    base: "fixed",
    tla: (t) => swap(t, "    withdraw:", "    \\* check and deduct in one step\n    withdraw:"),
    passed: true,
  },
];

describe("challenge.verify resists bypasses (real WASM)", () => {
  test.each(ATTEMPTS.map((a) => [`ch${a.chapter}: ${a.name}`, a] as const))("%s", async (_label, attempt) => {
    const check = await loadWasm();
    const def = chapter(attempt.chapter);
    const spec = attempt.base === "starter" ? def.starterSpec : def.fixedSpec;
    const tla = attempt.tla === undefined ? specSource(spec) : attempt.tla(specSource(spec));
    const cfg = attempt.cfg === undefined ? spec.cfg : attempt.cfg(spec.cfg);
    const result = check(tla, cfg, spec.checkOptions.deadlock);
    const verdict = def.challenge.verify(result, tla, cfg);
    expect({ passed: verdict.passed, status: result.status }).toMatchObject({ passed: attempt.passed });
    expect(verdict.feedback.length).toBeGreaterThan(0);
    expect(verdict.feedback).not.toMatch(/: $/);
    if (attempt.says !== undefined) expect(verdict.feedback).toContain(attempt.says);
  });
});

describe("source inspection helpers", () => {
  test("stripTlaComments removes line and nested block comments, keeps strings", () => {
    const src = 'A == 1 \\* gone\n(* outer (* inner *) still *)B == "(* kept *)"';
    expect(stripTlaComments(src)).toBe('A == 1 \nB == "(* kept *)"');
  });

  test("splitPlusCal separates the algorithm from the TLA+ around it", () => {
    const { algorithm, outside } = splitPlusCal(specSource(chapter(8).fixedSpec));
    expect(algorithm).toContain("balance := balance - amt;");
    expect(outside).not.toContain("algorithm");
    expect(definitionBody(outside, "NoOverdraft")).toBe("balance >= 0");
  });

  test("definitionBody stops at the next definition", () => {
    expect(definitionBody(specSource(chapter(5).starterSpec), "Next")).toBe(
      "\\E s \\in Seats : TakeFirst(s) \\/ TakeSecond(s) \\/ ReleaseBoth(s)",
    );
  });

  test("set and tuple literals split at the top level only", () => {
    expect(parseSetValue('{[type |-> "prepared", rm |-> "rm1"], [type |-> "commit"]}')).toEqual([
      '[type |-> "prepared", rm |-> "rm1"]',
      '[type |-> "commit"]',
    ]);
    expect(parseSetValue("{}")).toEqual([]);
    expect(parseTuple('<<"check", "Done">>')).toEqual(['"check"', '"Done"']);
  });
});

describe("toy state sync reads every real graph state", () => {
  test("each toy parser accepts every state_text of both specs", async () => {
    const check = await loadWasm();
    const parsers: Readonly<Record<number, (values: Readonly<Record<string, string>>, fixed: boolean) => unknown>> = {
      5: (v) => diningFromValues(v),
      6: (v) => schedFromValues(v),
      7: (v) => tpcFromValues(v, []),
      8: (v, fixed) => atmFromValues(v, fixed),
    };
    for (const def of CHAPTERS_PART2) {
      const parse = parsers[def.index];
      if (parse === undefined) throw new Error(`no parser for chapter ${def.index}`);
      for (const [fixed, spec] of [
        [false, def.starterSpec],
        [true, def.fixedSpec],
      ] as const) {
        const result = check(specSource(spec), spec.cfg, spec.checkOptions.deadlock);
        const states = result.states_text ?? [];
        expect(states.length).toBe(result.distinct ?? -1);
        for (const text of states) expect(parse(parseStateText(text), fixed)).not.toBeNull();
      }
    }
  });

  test("Ch 7 action labels: ReceiveDecision is unparameterized in tiger-tla", async () => {
    const check = await loadWasm();
    const spec = chapter(7).fixedSpec;
    const result = check(specSource(spec), spec.cfg, spec.checkOptions.deadlock);
    expect(result.actions).toContain("ReceiveDecision");
    expect(result.actions).not.toContain('ReceiveDecision("rm1")');
  });
});

describe("related presets", () => {
  test("every relatedPresetId exists in public/presets.js", () => {
    const presets = readFileSync(join(import.meta.dir, "../../../../public/presets.js"), "utf8");
    const ids = new Set([...presets.matchAll(/"id":\s*"([^"]+)"/g)].map((m) => m[1]));
    for (const def of CHAPTERS_PART2) {
      for (const id of def.relatedPresetIds) expect({ chapter: def.index, id, exists: ids.has(id) }).toEqual({ chapter: def.index, id, exists: true });
    }
  });
});

describe("Ch 8 conformance replay", () => {
  test("each preset reaches the exit code the native CLI returns", () => {
    for (const preset of TRACE_PRESETS) {
      expect(replayTrace(preset.lines, preset.lines.length, preset.requireAllFields).exitCode).toBe(preset.expectedExit);
    }
  });

  test("partial replay is unfinished until the last line", () => {
    const clean = TRACE_PRESETS.find((p) => p.id === "clean");
    if (clean === undefined) throw new Error("missing clean preset");
    expect(replayTrace(clean.lines, 1, false).exitCode).toBeNull();
  });
});
