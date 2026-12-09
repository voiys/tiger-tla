/**
 * V-16 / V-17 (DS G-09): every one of the 54 playground presets runs through the
 * real `site/public/tiger-tla.wasm` and returns a real verdict.
 *
 * - `site/public/presets.js` must be byte-identical to `../docs/presets.js` (the
 *   sync source) and expose 54 presets across exactly the 8 declared groups.
 * - Each preset runs on a FRESH wasm instance (no state bleeds between runs),
 *   through the same pipeline as `public/worker.js` (PlusCal translate, then
 *   `wasm_check` with the worker's flag bits).
 * - Verdicts are pinned in GOLDEN (status, exit code, distinct states, violated
 *   name). The same presets are then re-run through the docs/ baseline
 *   (`../docs/presets.js` + `../zig-out/bin/tiger-tla.wasm`, which is what
 *   sync-assets copies) and must match field for field.
 * - `public/worker.js` may differ from `../docs/worker.js` only by the
 *   root-absolute wasm URL patch that sync-assets applies.
 */
import { beforeAll, describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const SITE = join(import.meta.dir, "..");
const REPO = join(SITE, "..");

const FLAG_NO_DEADLOCK = 4;
const FLAG_SYMBOLIC = 8;
const FLAG_AUTO_SYMMETRY = 16;
const FLAG_GRAPH = 32;

const REAL_VERDICT_EXITS = new Set([0, 11, 12, 13]);
const CRASH_EXITS = new Set([1, 150, 151, 255]);

interface Preset {
  readonly id: string;
  readonly group: string;
  readonly name: string;
  readonly tla: string;
  readonly cfg: string;
  readonly deadlock: boolean;
  readonly symbolic: boolean;
  readonly symmetry: boolean;
}

interface PresetGroup {
  readonly id: string;
  readonly label: string;
}

interface PresetModule {
  readonly PRESETS: ReadonlyArray<Preset>;
  readonly PRESET_GROUPS: ReadonlyArray<PresetGroup>;
  readonly DEFAULT_PRESET_ID: string;
}

interface CheckResult {
  readonly status: string;
  readonly exit_code: number;
  readonly distinct: number;
  readonly generated: number;
  readonly depth: number;
  readonly violated_name?: string;
  readonly symbolic_active?: boolean;
  readonly symbolic_proved?: boolean;
  readonly auto_sym_active?: boolean;
  readonly message?: string;
  readonly graph?: unknown;
}

interface WasmExports {
  readonly memory: WebAssembly.Memory;
  readonly wasm_alloc: (len: number) => number;
  readonly wasm_free: (ptr: number, len: number) => void;
  readonly wasm_check: (tla: number, tlaLen: number, cfg: number, cfgLen: number, flags: number) => number;
  readonly wasm_pcal_translate: (src: number, srcLen: number) => number;
  readonly wasm_result_len: () => number;
}

const isPreset = (value: unknown): value is Preset => {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return (
    typeof v.id === "string" &&
    typeof v.group === "string" &&
    typeof v.name === "string" &&
    typeof v.tla === "string" &&
    typeof v.cfg === "string" &&
    typeof v.deadlock === "boolean" &&
    typeof v.symbolic === "boolean" &&
    typeof v.symmetry === "boolean"
  );
};

const loadPresets = async (file: string): Promise<PresetModule> => {
  const mod: unknown = await import(pathToFileURL(file).href);
  if (typeof mod !== "object" || mod === null) throw new Error(`${file} did not evaluate to a module`);
  const m = mod as Record<string, unknown>;
  if (!Array.isArray(m.PRESETS)) throw new Error(`${file} has no PRESETS array`);
  if (!Array.isArray(m.PRESET_GROUPS)) throw new Error(`${file} has no PRESET_GROUPS array`);
  if (typeof m.DEFAULT_PRESET_ID !== "string") throw new Error(`${file} has no DEFAULT_PRESET_ID`);
  const bad = m.PRESETS.findIndex((p: unknown) => !isPreset(p));
  if (bad !== -1) throw new Error(`${file} PRESETS[${bad}] has the wrong shape`);
  return m as unknown as PresetModule;
};

const encoder = new TextEncoder();
const decoder = new TextDecoder();

/** Mirrors `public/worker.js` runCheck(), on a fresh instance per call. */
const runPreset = async (module: WebAssembly.Module, preset: Preset): Promise<CheckResult> => {
  const instance = await WebAssembly.instantiate(module, {});
  const wasm = instance.exports as unknown as WasmExports;
  const alloc = (bytes: Uint8Array): number => {
    if (bytes.length === 0) return 0;
    const ptr = wasm.wasm_alloc(bytes.length);
    if (!ptr) throw new Error(`wasm_alloc(${bytes.length}) failed for ${preset.id}`);
    new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
    return ptr;
  };
  const readAndFree = (ptr: number, len: number): string => {
    if (!ptr || !len) return "";
    const copy = new Uint8Array(wasm.memory.buffer, ptr, len).slice();
    wasm.wasm_free(ptr, len);
    return decoder.decode(copy);
  };

  let tla = preset.tla;
  if (/--(?:fair\s+)?algorithm\b/.test(tla)) {
    const src = encoder.encode(tla);
    const srcPtr = alloc(src);
    const out = readAndFree(wasm.wasm_pcal_translate(srcPtr, src.length), wasm.wasm_result_len());
    if (srcPtr) wasm.wasm_free(srcPtr, src.length);
    if (out === "") throw new Error(`${preset.id}: PlusCal translation returned empty output`);
    if (out.startsWith("{")) throw new Error(`${preset.id}: PlusCal translation failed: ${out}`);
    tla = out;
  }

  const tlaBytes = encoder.encode(tla);
  const cfgBytes = encoder.encode(preset.cfg);
  const tlaPtr = alloc(tlaBytes);
  const cfgPtr = alloc(cfgBytes);
  let flags = FLAG_GRAPH;
  if (!preset.deadlock) flags |= FLAG_NO_DEADLOCK;
  if (preset.symbolic) flags |= FLAG_SYMBOLIC;
  if (preset.symmetry) flags |= FLAG_AUTO_SYMMETRY;
  try {
    const text = readAndFree(wasm.wasm_check(tlaPtr, tlaBytes.length, cfgPtr, cfgBytes.length, flags), wasm.wasm_result_len());
    if (text === "") throw new Error(`${preset.id}: wasm_check returned an empty result`);
    return JSON.parse(text) as CheckResult;
  } finally {
    if (tlaPtr) wasm.wasm_free(tlaPtr, tlaBytes.length);
    if (cfgPtr) wasm.wasm_free(cfgPtr, cfgBytes.length);
  }
};

type Golden = readonly [status: string, exit: number, distinct: number, violated?: string];

/** Pinned verdicts (tiger-tla.wasm == zig-out/bin/tiger-tla.wasm, 2026-12-08). */
const GOLDEN: Readonly<Record<string, Golden>> = {
  "light-switch": ["ok", 0, 2],
  turnstile: ["ok", 0, 7],
  "traffic-light": ["ok", 0, 4],
  "pin-lock": ["ok", 0, 5],
  "vending-machine": ["ok", 0, 12],
  "undo-redo": ["ok", 0, 10],
  thermostat: ["ok", 0, 10],
  "order-status": ["ok", 0, 5],
  "last-ticket": ["invariant", 12, 9],
  "double-charge": ["invariant", 12, 6],
  "cancel-vs-ship": ["invariant", 12, 6],
  "atm-withdraw": ["invariant", 12, 9],
  "bank-transfer": ["invariant", 12, 2],
  "stale-cache": ["invariant", 12, 7],
  "reset-link": ["invariant", 12, 9],
  "rate-limiter": ["invariant", 12, 5],
  diehard: ["invariant", 12, 14],
  river: ["invariant", 12, 10],
  hanoi: ["invariant", 12, 25],
  "bounded-counter": ["invariant", 12, 5],
  "two-key-vault": ["deadlock", 11, 6],
  "room-capacity": ["deadlock", 11, 4],
  "blocking-handshake": ["deadlock", 11, 4],
  philosophers: ["deadlock", 11, 14],
  "starved-elevator": ["property", 13, 5],
  "redirect-loop": ["property", 13, 4],
  starvation: ["property", 13, 8],
  "starvation-fixed": ["ok", 0, 8],
  "channel-delivery": ["ok", 0, 15],
  race: ["invariant", 12, 12],
  mesi: ["ok", 0, 14],
  "ticket-lock": ["ok", 0, 80],
  "bounded-queue": ["ok", 0, 41],
  "barrier-sync": ["ok", 0, 8],
  "two-phase-commit": ["ok", 0, 288],
  "tpc-buggy": ["invariant", 12, 26],
  "lease-lock": ["invariant", 12, 6],
  "raft-election": ["property", 13, 38],
  "paxos-voting": ["ok", 0, 599],
  "leader-election": ["ok", 0, 38],
  "alternating-bit": ["ok", 0, 21],
  "token-ring": ["ok", 0, 36],
  ewd998: ["ok", 0, 472],
  "lamport-mutex": ["ok", 0, 56],
  "span-tree": ["ok", 0, 10],
  "pluscal-peterson": ["ok", 0, 42],
  "pluscal-naive-lock": ["invariant", 12, 21],
  "pluscal-euclid": ["ok", 0, 4],
  "pluscal-bank": ["invariant", 12, 10],
  "symbolic-bank": ["ok", 0, 0],
  "symbolic-token-bucket": ["ok", 0, 0],
  "symbolic-overflow": ["invariant", 12, 0],
  "auto-symmetry": ["ok", 0, 45],
  "auto-symmetry-locks": ["ok", 0, 11],
};

const EXPECTED_GROUPS = ["everyday", "bugs", "stuck", "loops", "concurrency", "protocols", "pluscal", "proofs"];

let site: PresetModule;
let siteWasm: WebAssembly.Module;
const siteResults = new Map<string, CheckResult>();

beforeAll(async () => {
  site = await loadPresets(join(SITE, "public/presets.js"));
  siteWasm = await WebAssembly.compile(readFileSync(join(SITE, "public/tiger-tla.wasm")));
  for (const preset of site.PRESETS) siteResults.set(preset.id, await runPreset(siteWasm, preset));
});

describe("V-16 presets catalog", () => {
  test("public/presets.js is byte-identical to docs/presets.js", () => {
    const a = readFileSync(join(SITE, "public/presets.js"));
    const b = readFileSync(join(REPO, "docs/presets.js"));
    expect(a.equals(b)).toBe(true);
  });

  test("54 presets, 8 groups, unique ids, every preset in a declared group", () => {
    expect(site.PRESETS.length).toBe(54);
    expect(site.PRESET_GROUPS.map((g) => g.id)).toEqual(EXPECTED_GROUPS);
    const ids = site.PRESETS.map((p) => p.id);
    expect(new Set(ids).size).toBe(54);
    const groupIds = new Set(site.PRESET_GROUPS.map((g) => g.id));
    for (const p of site.PRESETS) expect({ id: p.id, group: p.group, declared: groupIds.has(p.group) }).toEqual({ id: p.id, group: p.group, declared: true });
    for (const g of EXPECTED_GROUPS) expect({ group: g, hasPresets: site.PRESETS.some((p) => p.group === g) }).toEqual({ group: g, hasPresets: true });
    expect(ids).toContain(site.DEFAULT_PRESET_ID);
    expect(Object.keys(GOLDEN).sort()).toEqual([...ids].sort());
  });
});

describe("V-17 all 54 presets through public/tiger-tla.wasm", () => {
  test("54/54 return a real verdict (exit 0/11/12/13, never a crash code)", () => {
    expect(siteResults.size).toBe(54);
    const crashed: Array<string> = [];
    for (const preset of site.PRESETS) {
      const r = siteResults.get(preset.id);
      if (r === undefined) throw new Error(`no result for ${preset.id}`);
      if (CRASH_EXITS.has(r.exit_code) || !REAL_VERDICT_EXITS.has(r.exit_code)) crashed.push(`${preset.id}: ${r.status}/${r.exit_code} ${r.message ?? ""}`);
      expect(Number.isInteger(r.distinct) && r.distinct >= 0).toBe(true);
      expect(Number.isInteger(r.generated) && r.generated >= 0).toBe(true);
    }
    expect(crashed).toEqual([]);
  });

  test("every verdict matches the pinned golden table", () => {
    for (const preset of site.PRESETS) {
      const r = siteResults.get(preset.id);
      const g = GOLDEN[preset.id];
      if (r === undefined || g === undefined) throw new Error(`missing result or golden for ${preset.id}`);
      expect({ id: preset.id, status: r.status, exit: r.exit_code, distinct: r.distinct }).toEqual({ id: preset.id, status: g[0], exit: g[1], distinct: g[2] });
    }
  });

  test("explicit-state presets report states and a graph; failing ones name what broke", () => {
    for (const preset of site.PRESETS) {
      const r = siteResults.get(preset.id);
      if (r === undefined) throw new Error(`no result for ${preset.id}`);
      if (!preset.symbolic) {
        expect({ id: preset.id, distinct: r.distinct > 0, graph: r.graph !== undefined }).toEqual({ id: preset.id, distinct: true, graph: true });
      } else {
        expect({ id: preset.id, symbolic_active: r.symbolic_active }).toEqual({ id: preset.id, symbolic_active: true });
      }
      if (r.exit_code === 12 || r.exit_code === 13) {
        expect({ id: preset.id, violated: typeof r.violated_name === "string" && r.violated_name.length > 0 }).toEqual({ id: preset.id, violated: true });
      }
      if (preset.symmetry) expect({ id: preset.id, auto_sym_active: r.auto_sym_active }).toEqual({ id: preset.id, auto_sym_active: true });
    }
  });

  test("results match the docs/ baseline (docs/presets.js + zig-out wasm) field for field", async () => {
    const baselineWasmPath = join(REPO, "zig-out/bin/tiger-tla.wasm");
    expect(existsSync(baselineWasmPath)).toBe(true);
    expect(readFileSync(baselineWasmPath).equals(readFileSync(join(SITE, "public/tiger-tla.wasm")))).toBe(true);
    const docs = await loadPresets(join(REPO, "docs/presets.js"));
    const docsWasm = await WebAssembly.compile(readFileSync(baselineWasmPath));
    expect(docs.PRESETS.length).toBe(54);
    for (const preset of docs.PRESETS) {
      const base = await runPreset(docsWasm, preset);
      const mine = siteResults.get(preset.id);
      if (mine === undefined) throw new Error(`site has no result for docs preset ${preset.id}`);
      const pick = (r: CheckResult) => ({ id: preset.id, status: r.status, exit: r.exit_code, distinct: r.distinct, generated: r.generated, depth: r.depth, violated: r.violated_name ?? null });
      expect(pick(mine)).toEqual(pick(base));
    }
  });

  test("public/worker.js differs from docs/worker.js only by the root-absolute wasm URL", () => {
    const pub = readFileSync(join(SITE, "public/worker.js"), "utf8");
    const docs = readFileSync(join(REPO, "docs/worker.js"), "utf8");
    expect(pub).toBe(docs.replace('fetch("tiger-tla.wasm")', 'fetch("/tiger-tla.wasm")'));
    expect(pub).not.toBe(docs);
  });
});
