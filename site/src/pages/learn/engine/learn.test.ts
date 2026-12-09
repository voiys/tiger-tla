/**
 * P-03a gate tests (motion blueprint §5 item 4 + TICKETS P-03a):
 *  - chapters 1–4 import in a DOM-less runtime (Edge Worker safety),
 *  - every starter/fixed spec is 1:1 line-locked and matches its BP line count,
 *  - every starter fails and every fixed spec + solutionTla passes
 *    `challenge.verify` against the REAL public/tiger-tla.wasm,
 *  - the concept DAG has zero forward references,
 *  - no chapter uses an operator the BP §3 matrix introduces later.
 */
import { beforeAll, describe, expect, test } from "bun:test";

import type { LearnChapterDef, WasmCheckRequest, WasmCheckResult } from "../../../contracts.ts";

// ---------------------------------------------------------------------------
// Real wasm, driven exactly like public/worker.js (minus PlusCal translation).
// ---------------------------------------------------------------------------

const FLAG_NO_DEADLOCK = 4;
const FLAG_SYMBOLIC = 8;
const FLAG_AUTO_SYMMETRY = 16;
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
  if (req.symbolic === true) flags |= FLAG_SYMBOLIC;
  if (req.symmetry === true) flags |= FLAG_AUTO_SYMMETRY;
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

// ---------------------------------------------------------------------------
// Load chapters with window/document booby-trapped: any module-scope DOM use throws.
// ---------------------------------------------------------------------------

let CHAPTERS: ReadonlyArray<LearnChapterDef>;
let specTla: (spec: LearnChapterDef["starterSpec"]) => string;

beforeAll(async () => {
  const trap = (name: string): PropertyDescriptor => ({
    configurable: true,
    get: () => {
      throw new Error(`module scope touched ${name}`);
    },
  });
  const globals = globalThis as Record<string, unknown>;
  expect(globals.window).toBeUndefined();
  expect(globals.document).toBeUndefined();
  Object.defineProperty(globalThis, "window", trap("window"));
  Object.defineProperty(globalThis, "document", trap("document"));
  try {
    CHAPTERS = (await import("../chapters/part1.ts")).CHAPTERS_PART1;
    specTla = (await import("./spec.ts")).specTla;
    await import("../chapters/index.ts");
    // The Edge Worker may import the static renderer: module scope must stay DOM-free.
    await import("../../../components/BilingualSpec.ts");
    await import("./verify.ts");
  } finally {
    delete globals.window;
    delete globals.document;
  }
  const bytes = await Bun.file(new URL("../../../../public/tiger-tla.wasm", import.meta.url)).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  wasm = instance.exports as unknown as WasmExports;
});

// Blueprint §4: [starter lines, fixed lines, starter result, fixed result]
const EXPECTED: Readonly<Record<string, {
  readonly lines: readonly [number, number];
  readonly starter: { readonly status: string; readonly exit: number; readonly distinct: number; readonly violated?: string };
  readonly fixed: { readonly status: string; readonly exit: number; readonly distinct: number };
}>> = {
  "01-states": { lines: [12, 12], starter: { status: "ok", exit: 0, distinct: 2 }, fixed: { status: "ok", exit: 0, distinct: 3 } },
  "02-nondeterminism": { lines: [35, 37], starter: { status: "invariant", exit: 12, distinct: 9, violated: "NeverOversold" }, fixed: { status: "ok", exit: 0, distinct: 8 } },
  "03-invariants": { lines: [39, 33], starter: { status: "invariant", exit: 12, distinct: 2, violated: "TotalConserved" }, fixed: { status: "ok", exit: 0, distinct: 3 } },
  "04-sets-functions": { lines: [33, 34], starter: { status: "invariant", exit: 12, distinct: 18, violated: "MutualExclusion" }, fixed: { status: "ok", exit: 0, distinct: 20 } },
};

// Operators the BP §3 matrix introduces in a LATER chapter, per chapter.
const FORBIDDEN: Readonly<Record<string, ReadonlyArray<RegExp>>> = {
  "01-states": [/\/\\/, /\\\//, /\bUNCHANGED\b/, /\\in\b/, /\bCONSTANTS?\b/, /\\E\b/, /\\A\b/, /\bEXTENDS\b/, /<>|\[\]|~>|\bWF_|\bSF_/],
  "02-nondeterminism": [/\\in\b/, /\bCONSTANTS?\b/, /\\E\b/, /\\A\b/, /\bEXCEPT\b/, /\|->/, /<>|\[\]|~>|\bWF_|\bSF_/],
  "03-invariants": [/\bCONSTANTS?\b/, /\\E\b/, /\\A\b/, /\bEXCEPT\b/, /\|->/, /\\cup\b/, /<>|\[\]|~>|\bWF_|\bSF_/],
  "04-sets-functions": [/<>|~>|\bWF_|\bSF_/, /\[\]\s*\[/, /%/, /\bNaturals\b/],
};

describe("chapters 1–4", () => {
  test("exports four chapters in index order", () => {
    expect(CHAPTERS.map((chapter) => chapter.index)).toEqual([1, 2, 3, 4]);
    expect(CHAPTERS.map((chapter): string => chapter.slug)).toEqual(Object.keys(EXPECTED));
  });

  test("every spec is 1:1 line-locked with non-empty TLA+/English rows", () => {
    for (const chapter of CHAPTERS) {
      const expected = EXPECTED[chapter.slug];
      for (const [kind, spec] of [["starter", chapter.starterSpec], ["fixed", chapter.fixedSpec]] as const) {
        const label = `${chapter.slug} ${kind}`;
        expect(spec.lines.length, label).toBeGreaterThanOrEqual(8);
        expect(spec.lines.length, label).toBe((kind === "starter" ? expected?.lines[0] : expected?.lines[1]) ?? -1);
        spec.lines.forEach((line, index) => {
          expect(line.line, label).toBe(index + 1);
          if (line.role === "blank") {
            expect([line.tla, line.en], `${label}:${line.line}`).toEqual(["", ""]);
          } else {
            expect(line.tla.trim().length, `${label}:${line.line} tla`).toBeGreaterThan(0);
            expect(line.en.trim().length, `${label}:${line.line} en`).toBeGreaterThan(0);
          }
          expect(line.tla.includes("\n") || line.en.includes("\n"), `${label}:${line.line}`).toBe(false);
        });
        expect(specTla(spec).split("\n").length, label).toBe(spec.lines.length);
        expect(spec.lines.filter((line) => line.role === "frame").every((line) => /UNCHANGED/.test(line.tla) && /unchanged/.test(line.en)), label).toBe(true);
      }
      expect(chapter.challenge.solutionTla).toBe(specTla(chapter.fixedSpec));
    }
  });

  test("starter fails and fixed/solution pass challenge.verify on the real wasm", () => {
    for (const chapter of CHAPTERS) {
      const expected = EXPECTED[chapter.slug];
      const cfg = chapter.challenge.solutionCfg ?? chapter.starterSpec.cfg;
      const run = (tla: string): WasmCheckResult =>
        check({ tla, cfg, deadlock: chapter.starterSpec.checkOptions.deadlock, graph: true });

      const starterTla = specTla(chapter.starterSpec);
      const starter = run(starterTla);
      expect(starter.status as string, chapter.slug).toBe(expected?.starter.status ?? "");
      expect(starter.exit_code, chapter.slug).toBe(expected?.starter.exit ?? -1);
      expect(starter.distinct, chapter.slug).toBe(expected?.starter.distinct ?? -1);
      expect(starter.violated_name, chapter.slug).toBe(expected?.starter.violated);
      expect(chapter.challenge.verify(starter, starterTla, cfg).passed, `${chapter.slug} starter`).toBe(false);

      const fixedTla = specTla(chapter.fixedSpec);
      const fixed = run(fixedTla);
      expect(fixed.status as string, chapter.slug).toBe(expected?.fixed.status ?? "");
      expect(fixed.exit_code, chapter.slug).toBe(expected?.fixed.exit ?? -1);
      expect(fixed.distinct, chapter.slug).toBe(expected?.fixed.distinct ?? -1);
      expect(chapter.challenge.verify(fixed, fixedTla, cfg).passed, `${chapter.slug} fixed`).toBe(true);

      const solution = run(chapter.challenge.solutionTla);
      expect(chapter.challenge.verify(solution, chapter.challenge.solutionTla, cfg).passed, `${chapter.slug} solution`).toBe(true);
    }
  });

  test("challenge.verify rejects adversarial bypasses on the real wasm", () => {
    const bySlug = (slug: string): LearnChapterDef => {
      const chapter = CHAPTERS.find((entry) => entry.slug === slug);
      if (chapter === undefined) throw new Error(`missing ${slug}`);
      return chapter;
    };
    const attempt = (slug: string, tla: string, cfg?: string): { readonly result: WasmCheckResult; readonly passed: boolean } => {
      const chapter = bySlug(slug);
      const usedCfg = cfg ?? chapter.challenge.solutionCfg ?? chapter.starterSpec.cfg;
      const result = check({ tla, cfg: usedCfg, deadlock: chapter.starterSpec.checkOptions.deadlock, graph: true });
      return { result, passed: chapter.challenge.verify(result, tla, usedCfg).passed };
    };
    const swap = (tla: string, from: string, to: string): string => {
      expect(tla.includes(from), `fixture anchor ${from}`).toBe(true);
      return tla.replace(from, to);
    };
    const starter = (slug: string): string => specTla(bySlug(slug).starterSpec);
    const fixed = (slug: string): string => specTla(bySlug(slug).fixedSpec);

    // Ch 1: three states containing "yellow" is not enough; the cycle and Init must be right.
    const wrongCycle = attempt("01-states", swap(swap(starter("01-states"), `ELSE IF light = "yellow" THEN light' = "red"`, `ELSE IF light = "red" THEN light' = "yellow"`), `IF light = "green" THEN light' = "red"`, `IF light = "green" THEN light' = "red"`));
    expect(wrongCycle.result.status as string).toBe("ok");
    expect(wrongCycle.result.distinct).toBe(3);
    expect(wrongCycle.passed, "green -> red -> yellow -> green").toBe(false);
    const allInit = attempt("01-states", ["---- MODULE TrafficLight ----", "VARIABLES light", `Init == light = "green" \\/ light = "yellow" \\/ light = "red"`, "Next == light' = light", "===="].join("\n"));
    expect(allInit.result.distinct).toBe(3);
    expect(allInit.passed, "all three colors as Init, stuttering Next").toBe(false);
    expect(attempt("01-states", `${starter("01-states")}\n\\* light' = "yellow"`).passed, "yellow only in a comment").toBe(false);

    // Ch 2: invariant hidden from the .cfg or redefined as TRUE still oversells.
    const ch2Line = `NeverOversold == tickets >= 0`;
    for (const cfg of ["INIT Init\nNEXT Next\n\\* INVARIANT NeverOversold\n", "INIT Init\nNEXT Next\n(* INVARIANT NeverOversold *)\n", "INIT Init\nNEXT Next\n"]) {
      const hidden = attempt("02-nondeterminism", starter("02-nondeterminism"), cfg);
      expect(hidden.result.status as string, cfg).toBe("ok");
      expect(hidden.passed, `cfg ${JSON.stringify(cfg)}`).toBe(false);
    }
    const trueInv = attempt("02-nondeterminism", swap(starter("02-nondeterminism"), ch2Line, "NeverOversold == TRUE"));
    expect(trueInv.result.status as string).toBe("ok");
    expect(trueInv.passed, "NeverOversold == TRUE").toBe(false);
    const nobodyBuys = attempt("02-nondeterminism", fixed("02-nondeterminism").replaceAll(`/\\ alice' = "done"`, `/\\ alice' = "buying"`));
    expect(nobodyBuys.passed, "Alice can never finish").toBe(false);

    // Ch 3: commented-out invariant, TRUE invariant, deadlock checking turned off.
    const ch3Cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n\\* INVARIANT TotalConserved\n";
    const ch3Hidden = attempt("03-invariants", starter("03-invariants"), ch3Cfg);
    expect(ch3Hidden.result.status as string).toBe("ok");
    expect(ch3Hidden.passed, "commented-out INVARIANT TotalConserved").toBe(false);
    const ch3True = attempt("03-invariants", swap(starter("03-invariants"), "TotalConserved == checking + savings = 100", "TotalConserved == TRUE"));
    expect(ch3True.result.status as string).toBe("ok");
    expect(ch3True.passed, "TotalConserved == TRUE").toBe(false);
    const ch3Or = attempt("03-invariants", swap(starter("03-invariants"), "TotalConserved == checking + savings = 100", "TotalConserved == checking + savings = 100 \\/ inFlight = 40"));
    expect(ch3Or.passed, "TotalConserved weakened with \\/").toBe(false);
    const ch3NoDeadlock = attempt("03-invariants", fixed("03-invariants"), `${bySlug("03-invariants").challenge.solutionCfg ?? ""}CHECK_DEADLOCK FALSE\n`);
    expect(ch3NoDeadlock.passed, "CHECK_DEADLOCK FALSE").toBe(false);
    const ch3Commented = attempt("03-invariants", fixed("03-invariants"), `${bySlug("03-invariants").challenge.solutionCfg ?? ""}\\* CHECK_DEADLOCK FALSE\n`);
    expect(ch3Commented.passed, "a commented-out CHECK_DEADLOCK FALSE is harmless").toBe(true);
    // The other documented fix (count inFlight in the rule) must still pass.
    const ch3Alt = attempt("03-invariants", swap(starter("03-invariants"), "TotalConserved == checking + savings = 100", "TotalConserved == checking + savings + inFlight = 100"));
    expect(ch3Alt.result.status as string).toBe("ok");
    expect(ch3Alt.passed, "inFlight-aware TotalConserved").toBe(true);

    // Ch 4: dropped/commented invariants, deadlock off, TRUE invariant, wrong client set.
    const ch4Cfg = bySlug("04-sets-functions").challenge.solutionCfg ?? "";
    for (const cfg of [
      ch4Cfg.replace("INVARIANT MutualExclusion", "\\* INVARIANT MutualExclusion"),
      ch4Cfg.replace("INVARIANT TypeOK", "(* INVARIANT TypeOK *)"),
      `${ch4Cfg}CHECK_DEADLOCK FALSE\n`,
    ]) {
      const bypass = attempt("04-sets-functions", fixed("04-sets-functions"), cfg);
      expect(bypass.result.status as string, cfg).toBe("ok");
      expect(bypass.passed, `cfg ${JSON.stringify(cfg)}`).toBe(false);
    }
    const ch4True = attempt(
      "04-sets-functions",
      swap(swap(starter("04-sets-functions"), "MutualExclusion ==", "MutualExclusion == TRUE"), `  \\A a, b \\in Clients`, `  \\* \\A a, b \\in Clients`),
    );
    expect(ch4True.result.status as string).toBe("ok");
    expect(ch4True.passed, "MutualExclusion == TRUE").toBe(false);
    const twoClients = attempt("04-sets-functions", fixed("04-sets-functions"), ch4Cfg.replace('{"c1", "c2", "c3"}', '{"c1", "c2"}'));
    expect(twoClients.result.status as string).toBe("ok");
    expect(twoClients.passed, "only two clients").toBe(false);
  });

  test("verify helpers strip comments and read the .cfg like the checker", async () => {
    const { cfgChecksInvariant, cfgDisablesDeadlock, definitionBody, stripTlaComments } = await import("./verify.ts");
    expect(stripTlaComments('a \\* gone\nb (* x (* nested *) y *) c "\\* kept"')).toBe('a \nb  c "\\* kept"');
    expect(cfgChecksInvariant("INVARIANT TypeOK\nINVARIANT Inv", "Inv")).toBe(true);
    expect(cfgChecksInvariant("INVARIANTS TypeOK Inv", "Inv")).toBe(true);
    expect(cfgChecksInvariant("INVARIANT TypeOK\n\\* INVARIANT Inv", "Inv")).toBe(false);
    expect(cfgChecksInvariant("(* INVARIANT Inv *)", "Inv")).toBe(false);
    expect(cfgDisablesDeadlock("CHECK_DEADLOCK  FALSE")).toBe(true);
    expect(cfgDisablesDeadlock("\\* CHECK_DEADLOCK FALSE")).toBe(false);
    expect(definitionBody("X ==\n  /\\ a = 1 \\* note\n  /\\ b = 2\nY == 3\n====", "X")).toBe("/\\ a = 1 \n  /\\ b = 2");
  });

  test("no operator from a later chapter (BP §3 zero-forward-reference matrix)", () => {
    for (const chapter of CHAPTERS) {
      for (const spec of [chapter.starterSpec, chapter.fixedSpec]) {
        const code = spec.lines.filter((line) => line.role !== "comment").map((line) => line.tla).join("\n");
        for (const pattern of FORBIDDEN[chapter.slug] ?? []) {
          expect(pattern.test(code), `${chapter.slug} uses ${pattern}`).toBe(false);
        }
      }
    }
  });
});

describe("engine", () => {
  test("concept DAG has zero forward references and the BP edges", async () => {
    const { hasForwardReference, layoutDag } = await import("./dag.ts");
    const { LEARN_CHAPTERS } = await import("../chapters/index.ts");
    const nodes = LEARN_CHAPTERS.map((chapter) => ({ slug: chapter.slug, index: chapter.index, prerequisites: chapter.prerequisites }));
    expect(hasForwardReference(nodes)).toBe(false);
    expect(LEARN_CHAPTERS.map((chapter) => chapter.index)).toEqual([...LEARN_CHAPTERS.map((chapter) => chapter.index)].sort((a, b) => a - b));
    const edges = layoutDag(nodes).edges.map((edge) => `${edge.from.slice(0, 2)}>${edge.to.slice(0, 2)}`);
    for (const edge of ["01>02", "02>03", "03>04"]) expect(edges).toContain(edge);
    expect(edges).not.toContain("01>03");
  });

  test("counterexample trace maps onto graph states", async () => {
    const { counterexampleWalk } = await import("./trace.ts");
    const { parseStateText } = await import("./spec.ts");
    const chapter = CHAPTERS[1];
    if (chapter === undefined) throw new Error("missing chapter 2");
    const result = check({ tla: specTla(chapter.starterSpec), cfg: chapter.starterSpec.cfg, deadlock: false, graph: true });
    const walk = counterexampleWalk(result);
    expect(walk?.unmatched).toBe(0);
    expect(walk?.steps.map((step) => step.action)).toEqual([null, "AliceChecks", "BobChecks", "AliceBuys", "BobBuys"]);
    const last = walk?.steps[walk.steps.length - 1]?.state ?? -1;
    expect(parseStateText(result.states_text?.[last] ?? "").tickets).toBe("-1");
  });

  test("renderBilingualSpecHtml is escaped and keeps both layers on every row", async () => {
    const { renderBilingualSpecHtml } = await import("../../../components/BilingualSpec.ts");
    for (const chapter of CHAPTERS) {
      const markup = renderBilingualSpecHtml(chapter.starterSpec, "en");
      expect(markup).not.toContain("<<");
      expect((markup.match(/class="bspec-row"/g) ?? []).length).toBe(chapter.starterSpec.lines.length);
      expect((markup.match(/bspec-layer bspec-tla/g) ?? []).length).toBe(chapter.starterSpec.lines.length);
      expect((markup.match(/bspec-layer bspec-en/g) ?? []).length).toBe(chapter.starterSpec.lines.length);
    }
  });

  test("stepSpring clamps deltaMs to 32ms and snaps under reduced motion", async () => {
    const { createSpring, stepSpring } = await import("./spring.ts");
    const spring = createSpring(0, 1);
    expect(stepSpring(spring, 5000, false)).toEqual(stepSpring(spring, 32, false));
    expect(stepSpring(spring, 16, true)).toEqual({ pos: 1, vel: 0, target: 1 });
  });
});
