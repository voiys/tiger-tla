import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { loadTigerTla, TigerTla } from "./tiger-tla-core.mjs";

const log = (msg) => process.stdout.write(`${msg}\n`);
const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "../..");
const wasmPath = path.join(repoRoot, "zig-out/bin/tiger-tla-core.wasm");
const wasmBytes = fs.readFileSync(wasmPath);

const baseMod = new WebAssembly.Module(wasmBytes);
assert.equal(WebAssembly.Module.imports(baseMod).length, 0, "wasm-core must have 0 imports");

const rawInst = await WebAssembly.instantiate(baseMod, {});
const rawExports = rawInst.exports;
assert.ok(rawExports.__indirect_function_table instanceof WebAssembly.Table);
const tiger = new TigerTla(rawInst);
assert.equal(tiger.abiVersion, 1);

const FORCED_GENERAL = { maxBytes: 256 * 1024 * 1024 };

function readExample(relDir, tlaName, cfgName = null) {
  const dir = path.join(repoRoot, "examples", relDir);
  const rootName = tlaName.replace(/\.tla$/, "");
  const source = fs.readFileSync(path.join(dir, tlaName), "utf8");
  const config = cfgName ? fs.readFileSync(path.join(dir, cfgName), "utf8") : null;
  const modules = [];
  for (const entry of fs.readdirSync(dir)) {
    if (!entry.endsWith(".tla") || entry === tlaName) continue;
    modules.push({
      name: entry.replace(/\.tla$/, ""),
      source: fs.readFileSync(path.join(dir, entry), "utf8"),
    });
  }
  return { root: { name: rootName, source }, modules, config };
}

function inlineSpec(name, body, config) {
  return {
    root: { name, source: `---- MODULE ${name} ----\n${body}\n====\n` },
    config,
  };
}

function finalStateBlock(traceText) {
  if (!traceText) return null;
  const parts = traceText.trim().split(/\n(?=State \d+:)/);
  return parts[parts.length - 1].trim();
}

function runCheck(ws, opts = {}) {
  const m = tiger.prepare(ws);
  try {
    const t0 = performance.now();
    const res = m.check(opts);
    return { res, ms: Math.round((performance.now() - t0) * 10) / 10 };
  } finally {
    m.close();
  }
}

function assertParity(label, ws, opts = {}, expect = {}) {
  const { res: jit, ms: jitMs } = runCheck(ws, opts);
  const { res: gen, ms: genMs } = runCheck(ws, { ...opts, ...FORCED_GENERAL });
  assert.equal(jit.status, gen.status, `${label}: status mismatch`);
  assert.equal(jit.distinct, gen.distinct, `${label}: distinct mismatch`);
  assert.equal(jit.generated, gen.generated, `${label}: generated mismatch`);
  assert.equal(jit.init_distinct, gen.init_distinct, `${label}: init_distinct mismatch`);
  assert.equal(jit.init_generated, gen.init_generated, `${label}: init_generated mismatch`);
  assert.equal(jit.depth, gen.depth, `${label}: depth mismatch`);
  assert.equal(jit.violated_name, gen.violated_name, `${label}: violated_name mismatch`);
  assert.equal(
    Boolean(jit.trace_text),
    Boolean(gen.trace_text),
    `${label}: trace presence mismatch`,
  );
  if (jit.trace_text && gen.trace_text) {
    const jitStates = jit.trace_text.trim().split(/\n(?=State \d+:)/);
    const genStates = gen.trace_text.trim().split(/\n(?=State \d+:)/);
    assert.equal(jitStates.length, genStates.length, `${label}: trace length mismatch`);
    assert.equal(
      finalStateBlock(jit.trace_text),
      finalStateBlock(gen.trace_text),
      `${label}: final trace state mismatch`,
    );
  }
  if (expect.usedBitpack !== undefined) {
    assert.equal(
      jit.used_bitpack,
      expect.usedBitpack,
      `${label}: expected used_bitpack=${expect.usedBitpack}, got ${jit.used_bitpack}`,
    );
  }
  assert.equal(gen.used_bitpack, false, `${label}: forced general must not report used_bitpack`);
  if (expect.status !== undefined) {
    assert.equal(jit.status, expect.status, `${label}: unexpected status ${jit.status}`);
  }
  log(
    `  PASS ${label}: status=${jit.status} distinct=${jit.distinct} gen=${jit.generated} ` +
      `depth=${jit.depth} jit=${jit.used_bitpack} (${jitMs}ms vs gen ${genMs}ms)`,
  );
  return { jit, gen };
}

log("\n=== Bounded JIT searches ===");
{
  function counter(next, safe = null) {
    return inlineSpec(
      "Bounded",
      [
        "EXTENDS Naturals",
        "VARIABLE x",
        "Init == x = 0",
        "TypeOK == x \\in 0..100",
        "Next == " + next,
        "Inv == TypeOK /\\ x # " + (safe ?? 101),
      ].join("\n"),
      "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n" + (safe === null ? "" : "INVARIANT Inv\n"),
    );
  }
  const finite = "x < 100 /\\ x' = x + 1";
  for (const [label, ws, cap, status, usedBitpack] of [
    ["under cap", counter(finite, 101), 500000, "ok", true],
    ["exact cap", counter(finite, 101), 101, "ok", true],
    ["finite cap", counter(finite), 5, "state_limit", true],
    ["infinite cap", counter("x' = x + 1"), 1000, "state_limit"],
    ["early violation", counter(finite, 3), 50, "invariant"],
    ["late violation", counter(finite, 50), 5, "state_limit"],
    ["boundary violation", counter(finite, 5), 5, "invariant"],
  ]) {
    const { jit, gen } = assertParity(
      label, ws, { maxStates: cap, checkDeadlock: false }, { status, usedBitpack },
    );
    assert.equal(jit.trace_text, gen.trace_text);
    if (status === "state_limit") {
      assert.equal(jit.message, "Search stopped: max_states limit reached.");
      assert.notEqual(jit.exit_code, 0);
    }
  }
  const tree = inlineSpec(
    "Tree",
    [
      "EXTENDS Naturals",
      "VARIABLE x",
      "Init == x = 1",
      "Next == x < 32768 /\\ (x' = x * 2 \\/ x' = x * 2 + 1)",
      "TypeOK == x \\in 1..65535",
      "Safe == x # 50001",
    ].join("\n"),
    "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nINVARIANT TypeOK\n",
  );
  assertParity("wide under cap", tree, { maxStates: 500000 }, { status: "ok", usedBitpack: true });
  assertParity("mid-expansion cap", tree, { maxStates: 50001 }, { status: "state_limit" });
  tree.config += "INVARIANT Safe\n";
  const { jit, gen } = assertParity(
    "wide same-level violation", tree, { maxStates: 50000 }, { status: "invariant" },
  );
  assert.equal(jit.trace_text, gen.trace_text);
  const deadlock = counter("x < 3 /\\ x' = x + 1", 101);
  deadlock.config = deadlock.config.replace("CHECK_DEADLOCK FALSE", "CHECK_DEADLOCK TRUE");
  assertParity("early deadlock", deadlock, { maxStates: 50 }, { status: "deadlock" });
  assertParity("late deadlock", deadlock, { maxStates: 2 }, { status: "state_limit" });
  const action = counter(finite, 101);
  action.root.source = action.root.source.replace("====", "Step == [][x' # 3]_x\n====");
  action.config += "PROPERTY Step\n";
  for (const [maxStates, status] of [
    [2, "state_limit"], [3, "action_property"], [50, "action_property"],
  ]) {
    const result = assertParity(
      "capped implied action " + maxStates, action, { maxStates }, { status },
    );
    assert.equal(result.jit.trace_text, result.gen.trace_text);
  }
}

log("=== 1. Real specs from examples/ ===");
const exampleCases = [
  {
    label: "TwoPhase(3)",
    ws: readExample("tlaplus-examples/transaction_commit", "TwoPhase.tla", "TwoPhase.cfg"),
    expect: { status: "ok" },
  },
  {
    label: "Philosophers(5)",
    ws: readExample("fast-suite/Philosophers", "Philosophers.tla", "Philosophers.cfg"),
    opts: { checkDeadlock: false },
    expect: { status: "ok" },
  },
  {
    label: "Queue(3,4)",
    ws: readExample("fast-suite/Queue", "Queue.tla", "Queue.cfg"),
    opts: { checkDeadlock: false },
    expect: { status: "ok", usedBitpack: true },
  },
  {
    label: "Store",
    ws: readExample("fast-suite/Store", "Store.tla", "Store.cfg"),
    opts: { checkDeadlock: false },
    expect: { status: "invariant" },
  },
  {
    label: "Commit(4)",
    ws: {
      ...readExample("fast-suite/Commit", "Commit.tla"),
      config: [
        "SPECIFICATION Spec",
        "CONSTANT Participants = {p1, p2, p3, p4}",
        "INVARIANTS TypeOK Consistent",
        "CHECK_DEADLOCK FALSE",
      ].join("\n"),
    },
    opts: { checkDeadlock: false },
    expect: { status: "ok" },
  },
  {
    label: "GameOfLife(3)",
    ws: {
      ...readExample("fast-suite/GameOfLife", "GameOfLife.tla"),
      config: "CONSTANT N = 3\nINVARIANT TypeOK\nSPECIFICATION Spec\n",
    },
    expect: { status: "ok" },
  },
  {
    label: "DeadlockGate(5)",
    ws: {
      ...readExample("bench-gates", "DeadlockGate.tla"),
      config: "CONSTANT Max = 5\nINVARIANT TypeOK\nSPECIFICATION Spec\nCHECK_DEADLOCK TRUE\n",
    },
    expect: { status: "deadlock" },
  },
  {
    label: "MCLamportMutex(3)",
    ws: readExample("tlaplus-examples/lamport_mutex", "MCLamportMutex.tla", "MCLamportMutex.cfg"),
    expect: { status: "ok" },
  },
  {
    label: "Pipeline36 (liveness decline)",
    ws: readExample("fast-suite/Pipeline36", "Pipeline36.tla", "Pipeline36.cfg"),
    expect: { usedBitpack: false },
  },
];

let jitHits = 0;
let declines = 0;
for (const tc of exampleCases) {
  const { jit } = assertParity(tc.label, tc.ws, tc.opts ?? {}, tc.expect ?? {});
  if (jit.used_bitpack) jitHits++;
  else declines++;
}
assert.ok(jitHits >= 4, `expected at least 4 example specs to hit WASM-JIT, got ${jitHits}`);
assert.ok(declines >= 1, `expected at least 1 example spec to decline, got ${declines}`);

log("\n=== 2. Edge cases: i32 overflow, div/mod, loops, seq, EXCEPT, host_eval ===");
const edgeCases = [
  {
    label: "i32 add overflow",
    ws: inlineSpec(
      "OvAdd",
      [
        "EXTENDS Integers",
        "VARIABLE x",
        "Init == x = 2147483646",
        "Next == x > 0 /\\ x' = x + 2",
        "Inv == x > 0",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
  },
  {
    label: "i32 sub overflow",
    ws: inlineSpec(
      "OvSub",
      [
        "EXTENDS Integers",
        "VARIABLE x",
        "Init == x = -2147483647",
        "Next == x < 0 /\\ x' = x - 2",
        "Inv == x < 0",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
  },
  {
    label: "i32 mul overflow",
    ws: inlineSpec(
      "OvMul",
      [
        "EXTENDS Integers",
        "VARIABLE x",
        "Init == x = 50000",
        "Next == x = 50000 /\\ x' = x * 50000",
        "Inv == x > 0",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
  },
  {
    label: "i32 neg overflow",
    ws: inlineSpec(
      "OvNeg",
      [
        "EXTENDS Integers",
        "VARIABLE x",
        "Init == x = (-2147483647) - 1",
        "Next == x < 0 /\\ x' = -x",
        "Inv == x # 0",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
  },
  {
    label: "div/mod Euclidean negative dividend",
    ws: inlineSpec(
      "DivModNeg",
      [
        "EXTENDS Integers",
        "VARIABLES a, q, r",
        "TypeOK == a \\in -7..7 /\\ q \\in -4..4 /\\ r \\in -4..4",
        "Init == a = -7 /\\ q = 0 /\\ r = 0",
        "Next == a < 7 /\\ a' = a + 1 /\\ q' = a \\div 3 /\\ r' = a % 3",
        "Inv == (q = 0 /\\ r = 0) \\/ (q = (a - 1) \\div 3 /\\ r = (a - 1) % 3)",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
    expect: { status: "ok", usedBitpack: true },
  },
  {
    label: "div by zero bail",
    ws: inlineSpec(
      "DivZero",
      [
        "EXTENDS Integers",
        "VARIABLES x, d",
        "Init == x = 0 /\\ d \\in {0, 2}",
        "Next == x = 0 /\\ x' = 6 \\div d /\\ UNCHANGED d",
        "Inv == x >= 0",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
    expect: { status: "runtime_error" },
  },
  {
    label: "mod negative divisor bail",
    ws: inlineSpec(
      "ModNegDiv",
      [
        "EXTENDS Integers",
        "VARIABLES x, d",
        "Init == x = 0 /\\ d \\in {-2, 3}",
        "Next == x = 0 /\\ x' = 5 % d /\\ UNCHANGED d",
        "Inv == x >= 0",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
    expect: { status: "runtime_error" },
  },
  {
    label: "loops all/any/emit + empty range + inner LET + guard",
    ws: inlineSpec(
      "LoopsEdge",
      [
        "EXTENDS Integers, FiniteSets",
        "VARIABLES s, x",
        "TypeOK == s \\subseteq {1, 2, 3} /\\ x \\in 0..4",
        "Init == s = {1, 3} /\\ x = 0",
        "EmitLoop == \\E v \\in 1..4 : LET y == v + 1 IN y <= 4 /\\ x' = y /\\ UNCHANGED s",
        "EmptyLoop == \\E v \\in 1..0 : x' = v /\\ UNCHANGED s",
        "SetBitEmit == \\E k \\in s : x' = k /\\ s' = s \\ {k}",
        "IdxEmit == \\E w \\in {10, 20, 30} : x' = w \\div 10 /\\ UNCHANGED s",
        "Next == EmitLoop \\/ EmptyLoop \\/ SetBitEmit \\/ IdxEmit",
        "AllInv == \\A a \\in 1..0 : FALSE",
        "AnyInv == (x = 0) \\/ (\\E k \\in s : k > 0) \\/ (s = {})",
        "NestedLet == \\A i \\in 1..3 : LET outer == i * 2 IN (\\A j \\in 1..0 : FALSE) /\\ outer = i * 2",
        "OuterLocalEmptyLoop == LET a == x IN (\\E j \\in 1..0 : j = 99) \\/ a >= 0",
        "Inv == TypeOK /\\ AllInv /\\ AnyInv /\\ NestedLet /\\ OuterLocalEmptyLoop",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
    expect: { status: "ok", usedBitpack: true },
  },
  {
    label: "emit loop guard + local restore across iterations",
    ws: inlineSpec(
      "EmitRestore",
      [
        "EXTENDS Integers",
        "VARIABLES a, b",
        "Init == a = 0 /\\ b = 0",
        "Next == \\E v \\in 1..5 :",
        "  LET t == v * 2 IN",
        "    /\\ v # 3",
        "    /\\ IF v \\in {2, 4} THEN a' = t /\\ b' = a ELSE a' = a /\\ b' = t",
        "Inv == a \\in 0..10 /\\ b \\in 0..10",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
    expect: { status: "ok", usedBitpack: true },
  },
  {
    label: "bit_rules + delta_rules + fast membership pred",
    ws: inlineSpec(
      "RulesFast",
      [
        "EXTENDS Integers",
        "VARIABLES flag, cnt",
        "Init == flag = FALSE /\\ cnt = 0",
        "Flip == flag' = ~flag /\\ UNCHANGED cnt",
        "Inc == cnt < 4 /\\ cnt' = cnt + 1 /\\ UNCHANGED flag",
        "Next == Flip \\/ Inc",
        "MemInv == cnt \\in {0, 1, 2, 3, 4}",
        "FlagInv == flag \\in BOOLEAN",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANTS MemInv FlagInv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
    expect: { status: "ok", usedBitpack: true },
  },
  {
    label: "seq Append/Tail/Head/Len + EXCEPT",
    ws: inlineSpec(
      "SeqExcept",
      [
        "EXTENDS Naturals, Sequences",
        "VARIABLES q, m",
        "TypeOK == q \\in Seq(1..3) /\\ Len(q) <= 3 /\\ m \\in [1..3 -> 0..3]",
        "Init == q = <<>> /\\ m = [i \\in 1..3 |-> 0]",
        "Push == Len(q) < 3 /\\ q' = Append(q, Len(q) + 1) /\\ m' = [m EXCEPT ![Len(q) + 1] = IF @ < 3 THEN @ + 1 ELSE @]",
        "Pop == q # <<>> /\\ m' = [m EXCEPT ![Head(q)] = 0] /\\ q' = Tail(q)",
        "Next == Push \\/ Pop",
        "Inv == TypeOK /\\ Len(q) <= 3 /\\ m[1] \\in 0..3 /\\ m[2] \\in 0..3 /\\ m[3] \\in 0..3",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
    expect: { status: "ok", usedBitpack: true },
  },
  {
    label: "EXCEPT out-of-domain bail",
    ws: inlineSpec(
      "ExceptOod",
      [
        "EXTENDS Naturals",
        "VARIABLES m, x",
        "Init == m = [i \\in 1..2 |-> i] /\\ x = 0",
        "Next == x = 0 /\\ x' = 1 /\\ m' = [m EXCEPT ![3] = 9]",
        "Inv == x \\in 0..1",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
  },
  {
    label: "mixed host_eval fallback + invariant violation trace",
    ws: inlineSpec(
      "HostEvalTrace",
      [
        "EXTENDS Naturals",
        "VARIABLES x, tag",
        "Init == x = 0 /\\ tag = \"a\"",
        "Step == x < 4 /\\ x' = x + 1 /\\ tag' = IF x = 2 THEN \"b\" ELSE tag",
        "Next == Step",
        "Inv == ~(x = 3 /\\ tag = \"b\")",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
    expect: { status: "invariant" },
  },
  {
    label: "decline spec (unbounded string concat)",
    ws: inlineSpec(
      "StrDecline",
      [
        "EXTENDS Naturals, Sequences",
        "VARIABLE s",
        "Init == s = \"x\"",
        "Next == Len(s) < 4 /\\ s' = s \\o \"y\"",
        "Inv == Len(s) <= 4",
      ].join("\n"),
      "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    ),
    opts: { checkDeadlock: false },
    expect: { status: "ok", usedBitpack: false },
  },
];

for (const tc of edgeCases) {
  assertParity(tc.label, tc.ws, tc.opts ?? {}, tc.expect ?? {});
}

log("\n=== 3. Deadlock toggle on the SAME Model handle ===");
{
  const ws = inlineSpec(
    "DeadlockToggle",
    [
      "EXTENDS Naturals",
      "VARIABLE x",
      "TypeOK == x \\in 0..3",
      "Init == x = 0",
      "Next == x < 3 /\\ x' = x + 1",
      "Inv == TypeOK",
    ].join("\n"),
    "INIT Init\nNEXT Next\nINVARIANT Inv\n",
  );
  const m = tiger.prepare(ws);
  try {
    const r1 = m.check({ checkDeadlock: true });
    assert.equal(r1.status, "deadlock");
    assert.equal(r1.distinct, 4);

    const r2 = m.check({ checkDeadlock: false });
    assert.equal(r2.status, "ok");
    assert.equal(r2.distinct, 4);
    assert.equal(r2.used_bitpack, true);

    const r3 = m.check({ checkDeadlock: true });
    assert.equal(r3.status, "deadlock");
    assert.equal(r3.distinct, 4);

    const r4 = m.check({ checkDeadlock: false });
    assert.equal(r4.status, "ok");
    assert.equal(r4.distinct, 4);
    assert.equal(r4.used_bitpack, true);
    log(
      `  PASS deadlock toggle (true->false->true->false): ` +
        `r1=${r1.status}(jit=${r1.used_bitpack}) ` +
        `r2=${r2.status}(jit=${r2.used_bitpack}) ` +
        `r3=${r3.status}(jit=${r3.used_bitpack}) ` +
        `r4=${r4.status}(jit=${r4.used_bitpack})`,
    );
  } finally {
    m.close();
  }
}

log("\n=== 4. CSP / WebAssembly.Module throw fallback ===");
{
  const ws = readExample("fast-suite/Philosophers", "Philosophers.tla", "Philosophers.cfg");
  const expected = runCheck(ws, { checkDeadlock: false }).res;
  const origModule = WebAssembly.Module;
  WebAssembly.Module = class {
    constructor() {
      throw new Error("CSP blocked dynamic WebAssembly compilation");
    }
  };
  let fallback;
  try {
    fallback = runCheck(ws, { checkDeadlock: false }).res;
  } finally {
    WebAssembly.Module = origModule;
  }
  assert.equal(fallback.used_bitpack, false, "CSP fallback must not report used_bitpack");
  assert.equal(fallback.status, expected.status);
  assert.equal(fallback.distinct, expected.distinct);
  assert.equal(fallback.generated, expected.generated);
  assert.equal(fallback.depth, expected.depth);
  log(`  PASS CSP fallback: status=${fallback.status} distinct=${fallback.distinct} jit=false`);
}

log("\n=== 5. Table slot reuse leak test (50 prepare -> check -> close cycles) ===");
{
  const ws = inlineSpec(
    "SlotReuse",
    [
      "EXTENDS Naturals",
      "VARIABLE x",
      "TypeOK == x \\in 0..10",
      "Init == x = 0",
      "Next == x < 10 /\\ x' = x + 1",
      "Inv == TypeOK",
    ].join("\n"),
    "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
  );
  let afterFirst = 0;
  let afterLast = 0;
  let jitCount = 0;
  for (let i = 0; i < 50; i++) {
    const m = tiger.prepare(ws);
    try {
      const r = m.check({ checkDeadlock: false });
      assert.equal(r.status, "ok");
      assert.equal(r.distinct, 11);
      if (r.used_bitpack) jitCount++;
    } finally {
      m.close();
    }
    const len = rawExports.__indirect_function_table.length;
    if (i === 0) afterFirst = len;
    afterLast = len;
  }
  assert.equal(jitCount, 50, `expected all 50 cycles to hit JIT, got ${jitCount}`);
  assert.equal(
    afterLast,
    afterFirst,
    `__indirect_function_table grew from ${afterFirst} to ${afterLast} over 50 cycles`,
  );
  log(
    `  PASS 50 cycles: jit=${jitCount}/50, table.length afterFirst=${afterFirst} after50=${afterLast}`,
  );
}

log("\n=== 6. One-shot tiger.check(workspace) valid + rejected JSON ===");
{
  const fresh = await loadTigerTla(baseMod);
  const validWs = inlineSpec(
    "OneShotOk",
    [
      "EXTENDS Naturals",
      "VARIABLE x",
      "TypeOK == x \\in 0..5",
      "Init == x = 0",
      "Next == x < 5 /\\ x' = x + 1",
      "Inv == TypeOK",
    ].join("\n"),
    "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
  );
  const okJit = fresh.check(validWs, { checkDeadlock: false });
  const okGen = fresh.check(validWs, { checkDeadlock: false, ...FORCED_GENERAL });
  assert.equal(okJit.status, "ok");
  assert.equal(okJit.distinct, 6);
  assert.equal(okJit.generated, okGen.generated);
  assert.equal(okJit.depth, okGen.depth);
  assert.equal(okJit.used_bitpack, true);
  assert.equal(okGen.used_bitpack, false);

  const badWs = inlineSpec(
    "OneShotBad",
    "VARIABLE x\nInit == x = (((((\n",
    "INIT Init\n",
  );
  const badJit = fresh.check(badWs);
  const badGen = fresh.check(badWs, FORCED_GENERAL);
  assert.equal(badJit.status, "parse_error");
  assert.equal(badJit.status, badGen.status);
  assert.equal(badJit.exit_code, badGen.exit_code);
  assert.equal(badJit.message, badGen.message);
  log(
    `  PASS one-shot: valid=${okJit.status}(jit=${okJit.used_bitpack}), ` +
      `invalid=${badJit.status}(exit=${badJit.exit_code})`,
  );
}

log("\n=== 7. Regression tests (HostInv, SymBasic, TraceSession busy/isolation, AssumeDeadlock) ===");
{
  // 1) HostInv: jit_host_eval must receive param_cur (not stale ctx.cur) in predicates.
  const hostInvOkWs = inlineSpec(
    "HostInvOk",
    [
      "EXTENDS Naturals",
      "VARIABLE x",
      "TypeOK == x \\in 0..5",
      "ChooseX == CHOOSE y \\in 0..5 : y = x",
      "Init == x = 0",
      "Next == x < 5 /\\ x' = x + 1",
      "Inv == ChooseX = x",
    ].join("\n"),
    "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n",
  );
  assertParity(
    "HostInvOk",
    hostInvOkWs,
    { checkDeadlock: false },
    { status: "ok", usedBitpack: true },
  );
  const hostInvWs = inlineSpec(
    "HostInv",
    [
      "EXTENDS Naturals",
      "VARIABLE x",
      "TypeOK == x \\in 0..5",
      "ChooseX == CHOOSE y \\in 0..5 : y = x",
      "Init == x = 0",
      "Next == x < 5 /\\ x' = x + 1",
      "Inv == ChooseX < 3",
    ].join("\n"),
    "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n",
  );
  const { jit: hi } = assertParity(
    "HostInv",
    hostInvWs,
    { checkDeadlock: false },
    { status: "invariant" },
  );
  assert.equal(hi.violated_name, "Inv");

  // 2) SymBasic: WasmJitCache.prepare must materialize prog.symmetry into JitSym.
  const symWs = inlineSpec(
    "SymBasic",
    [
      "EXTENDS Naturals, TLC",
      "CONSTANT Procs",
      "VARIABLE busy",
      "Perms == Permutations(Procs)",
      "Init == busy = [p \\in Procs |-> FALSE]",
      "Next == \\E p \\in Procs : ~busy[p] /\\ busy' = [busy EXCEPT ![p] = TRUE]",
      "Inv == busy \\in [Procs -> BOOLEAN]",
    ].join("\n"),
    [
      "INIT Init",
      "NEXT Next",
      "INVARIANT Inv",
      "CONSTANT Procs = {p1, p2, p3}",
      "SYMMETRY Perms",
      "CHECK_DEADLOCK FALSE",
    ].join("\n"),
  );
  const { jit: symRes } = assertParity(
    "SymBasic",
    symWs,
    { checkDeadlock: false },
    { status: "ok", usedBitpack: true },
  );
  assert.equal(symRes.distinct, 4);
  assert.equal(symRes.generated, 7);

  // 3) TraceSession busy + cross-model table-slot isolation.
  const wsA = inlineSpec(
    "BusyModelA",
    [
      "EXTENDS Naturals",
      "VARIABLE x",
      "Init == x = 0",
      "Next == x' = (x + 1) % 6",
      "Inv == x \\in 0..5",
    ].join("\n"),
    "INIT Init\nNEXT Next\nINVARIANT Inv\n",
  );
  const wsB = inlineSpec(
    "BusyModelB",
    [
      "EXTENDS Naturals",
      "VARIABLE y",
      "Init == y = 0",
      "Next == y' = (y + 1) % 21",
      "Inv == y \\in 0..20",
    ].join("\n"),
    "INIT Init\nNEXT Next\nINVARIANT Inv\n",
  );
  const mA = tiger.prepare(wsA);
  let mB = null;
  let sess = null;
  try {
    const rA1 = mA.check({ checkDeadlock: true });
    assert.equal(rA1.status, "ok");
    assert.equal(rA1.distinct, 6);
    assert.equal(rA1.used_bitpack, true);

    sess = mA.startTraceSession();
    assert.throws(() => mA.close(), { code: -4 });
    assert.equal(mA.closed, false);
    assert.throws(
      () => mA.check({ checkDeadlock: false }),
      (err) => err && err.code === -4,
      "busy model check with toggled checkDeadlock must throw RC_BUSY (-4)",
    );
    sess.close();
    sess = null;

    mB = tiger.prepare(wsB);
    const rB = mB.check({ checkDeadlock: true });
    assert.equal(rB.status, "ok");
    assert.equal(rB.distinct, 21);
    assert.equal(rB.used_bitpack, true);

    const rA2 = mA.check({ checkDeadlock: true });
    assert.equal(rA2.status, "ok");
    assert.equal(rA2.distinct, 6);
    assert.equal(rA2.used_bitpack, true);
    log("  PASS TraceSession busy + cross-model table-slot isolation: mA.distinct=6, mB.distinct=21");
  } finally {
    if (sess) sess.close();
    if (mB) mB.close();
    mA.close();
  }

  // 4) AssumeDeadlock: ASSUME TLCGet("config").deadlock must match general across toggles.
  const assumeWs = inlineSpec(
    "AssumeDeadlock",
    [
      "EXTENDS Naturals, TLC",
      "VARIABLE x",
      "ASSUME TLCGet(\"config\").deadlock = TRUE",
      "Init == x = 0",
      "Next == x' = (x + 1) % 3",
      "Inv == x \\in 0..2",
    ].join("\n"),
    "INIT Init\nNEXT Next\nINVARIANT Inv\n",
  );
  assertParity(
    "AssumeDeadlock(false)",
    assumeWs,
    { checkDeadlock: false },
    { status: "assumption", usedBitpack: false },
  );
  assertParity(
    "AssumeDeadlock(true)",
    assumeWs,
    { checkDeadlock: true },
    { status: "ok", usedBitpack: true },
  );
  const mAssume = tiger.prepare(assumeWs);
  try {
    const t1 = mAssume.check({ checkDeadlock: true });
    assert.equal(t1.status, "ok");
    assert.equal(t1.used_bitpack, true);
    const f1 = mAssume.check({ checkDeadlock: false });
    assert.equal(f1.status, "assumption");
    assert.equal(f1.used_bitpack, false);
    const t2 = mAssume.check({ checkDeadlock: true });
    assert.equal(t2.status, "ok");
    assert.equal(t2.used_bitpack, true);
    log("  PASS AssumeDeadlock same-handle toggle (true->false->true)");
  } finally {
    mAssume.close();
  }
}

log("\n=== 8. E1+E4 tests (seq delta rules, lut_lookup, table pool, fast-cand) ===");
{
  const q = runCheck(readExample("fast-suite/Queue", "Queue.tla", "Queue.cfg"), {
    checkDeadlock: false,
  }).res;
  assert.equal(q.used_bitpack, true);
  assert.equal(q.distinct, 44044);
  assert.equal(q.generated, 87361);
  assert.equal(q.depth, 15);
  log("  PASS Queue(3,4) exact parity: distinct=44044 gen=87361 depth=15 jit=true");

  // .tail empty bail, .append_head reading cur not next, .append_constant full bail,
  // and self-aliasing q' = Append(Tail(q), x).
  const seqDeltaCases = [
    {
      label: "seq delta tail empty bail",
      ws: inlineSpec(
        "SeqDeltaTailEmpty",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLE q",
          "TypeOK == q \\in Seq(1..2) /\\ Len(q) <= 2",
          "Init == q = <<>>",
          "Step == (q' = Tail(q)) \\/ (Len(q) < 2 /\\ q' = Append(q, 1))",
          "Next == Step",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
    },
    {
      label: "seq delta append_head reads cur not next",
      ws: inlineSpec(
        "SeqDeltaAppendHeadCur",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES q, r",
          "TypeOK == q \\in Seq(1..3) /\\ Len(q) <= 3 /\\ r \\in Seq(1..3) /\\ Len(r) <= 3",
          "Init == q = <<1, 2>> /\\ r = <<>>",
          "Step == q # <<>> /\\ Len(r) < 3 /\\ q' = Tail(q) /\\ r' = Append(r, Head(q))",
          "Refill == q = <<>> /\\ q' = <<3, 1>> /\\ r' = <<>>",
          "Next == Step \\/ Refill",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "seq delta append_constant full bail",
      ws: inlineSpec(
        "SeqDeltaAppendFull",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLE q",
          "TypeOK == q \\in Seq(1..2) /\\ Len(q) <= 2",
          "Init == q = <<1>>",
          "Step == (q' = Append(q, 2)) \\/ (q # <<>> /\\ q' = Tail(q))",
          "Next == Step",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
    },
    {
      label: "seq delta self-aliasing Append(Tail(q), x)",
      ws: inlineSpec(
        "SeqDeltaAlias",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLE q",
          "TypeOK == q \\in Seq(1..3) /\\ Len(q) <= 3",
          "Init == q = <<1, 2, 3>>",
          "Rotate == q # <<>> /\\ q' = Append(Tail(q), Head(q))",
          "PushOne == q # <<>> /\\ q' = Append(Tail(q), 2)",
          "Next == Rotate \\/ PushOne",
          "Inv == TypeOK /\\ Len(q) = 3",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline lut_lookup valid + OOB/negative bail",
      ws: inlineSpec(
        "LutOobNeg",
        [
          "EXTENDS Integers, Sequences",
          "VARIABLES q, x, i",
          "Pairs == {<<1, 10>>, <<2, 20>>}",
          "TypeOK == q \\in Seq(Pairs) /\\ Len(q) <= 2 /\\ x \\in 0..20 /\\ i \\in -1..3",
          "Init == q = <<<<1, 10>>, <<2, 20>>>> /\\ x = 0 /\\ i = 1",
          "PickHead == q # <<>> /\\ x' = Head(q)[2] /\\ UNCHANGED <<q, i>>",
          "PickIdx == i' \\in {-1, 0, 1, 2, 3} /\\ x' = x /\\ UNCHANGED q",
          "UseBad == (i < 1 \\/ i > 2) /\\ x' = q[i][2] /\\ UNCHANGED <<q, i>>",
          "Next == PickHead \\/ PickIdx \\/ UseBad",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
    },
    {
      label: "fast-cand sanity: CONSTRAINT spec filters without hiding violation",
      ws: inlineSpec(
        "FastCandCons",
        [
          "EXTENDS Naturals",
          "VARIABLES a, b",
          "TypeOK == a \\in 0..4 /\\ b \\in 0..4",
          "Init == a = 0 /\\ b = 0",
          "IncA == a < 4 /\\ a' = a + 1 /\\ UNCHANGED b",
          "IncB == b < 4 /\\ b' = b + 1 /\\ UNCHANGED a",
          "Next == IncA \\/ IncB",
          "Cons == a <= 3",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "fast-cand sanity: CONSTRAINT filtered state invariant violation",
      ws: inlineSpec(
        "FastCandConsViol",
        [
          "EXTENDS Naturals",
          "VARIABLES a, b",
          "TypeOK == a \\in 0..4 /\\ b \\in 0..4",
          "Init == a = 0 /\\ b = 0",
          "IncA == a < 4 /\\ a' = a + 1 /\\ UNCHANGED b",
          "IncB == b < 4 /\\ b' = b + 1 /\\ UNCHANGED a",
          "Next == IncA \\/ IncB",
          "Cons == a + b <= 5",
          "Inv == a + b <= 5",
        ].join("\n"),
        "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "invariant", usedBitpack: false },
    },
    {
      label: "fast-cand sanity: untrusted speculative domain (jit=true)",
      ws: inlineSpec(
        "FastCandUntrustedDom",
        [
          "EXTENDS Naturals",
          "VARIABLES a, b",
          "Init == a = 0 /\\ b = 0",
          "Next == (a < 50 /\\ a' = a + 1 /\\ UNCHANGED b) \\/ (b < 2 /\\ b' = b + 1 /\\ UNCHANGED a)",
          "Inv == a <= 50 /\\ b <= 2",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "fast-cand sanity: untrusted domain escape bails to general",
      ws: inlineSpec(
        "FastCandUntrustedEscape",
        [
          "EXTENDS Naturals",
          "VARIABLES a, b",
          "Init == a = 0 /\\ b = 0",
          "Next == (a < 300 /\\ a' = a + 1 /\\ UNCHANGED b) \\/ (b < 2 /\\ b' = b + 1 /\\ UNCHANGED a)",
          "Inv == a <= 300 /\\ b <= 2",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok" },
    },
  ];
  for (const tc of seqDeltaCases) {
    assertParity(tc.label, tc.ws, tc.opts ?? {}, tc.expect ?? {});
  }

  // WasmTablePool reuse: 5 consecutive checks of Commit(4) must not grow memory on runs 2-5.
  const commitWs = {
    ...readExample("fast-suite/Commit", "Commit.tla"),
    config: [
      "SPECIFICATION Spec",
      "CONSTANT Participants = {p1, p2, p3, p4}",
      "INVARIANTS TypeOK Consistent",
      "CHECK_DEADLOCK FALSE",
    ].join("\n"),
  };
  let memAfterFirst = 0;
  let memAfterLast = 0;
  for (let i = 0; i < 5; i++) {
    const r = runCheck(commitWs, { checkDeadlock: false }).res;
    assert.equal(r.status, "ok");
    assert.equal(r.used_bitpack, true);
    const bytes = rawExports.memory.buffer.byteLength;
    if (i === 0) memAfterFirst = bytes;
    else assert.equal(bytes, memAfterFirst, `memory grew on Commit(4) run ${i + 1}`);
    memAfterLast = bytes;
  }
  log(
    `  PASS WasmTablePool Commit(4) x5: memory stayed ${memAfterFirst} bytes ` +
      `(run5=${memAfterLast})`,
  );
}

log("\n=== 9. E2+E5a tests (inline emit, intra-module invs, batch loop, multi-lane) ===");
{
  const e2Cases = [
    {
      label: "inline-emit inv violation (no constraint/sym)",
      ws: inlineSpec(
        "E2InvViol",
        [
          "EXTENDS Naturals",
          "VARIABLES a, b",
          "TypeOK == a \\in 0..5 /\\ b \\in 0..5",
          "Init == a = 0 /\\ b = 0",
          "Next == (a < 5 /\\ a' = a + 1 /\\ UNCHANGED b) \\/ (b < 5 /\\ b' = b + 1 /\\ UNCHANGED a)",
          "BadInv == a + b < 7",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANTS TypeOK BadInv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "invariant" },
    },
    {
      label: "inline-emit inv using scratch_out (div/mod + host_eval)",
      ws: inlineSpec(
        "E2InvScratch",
        [
          "EXTENDS Integers",
          "VARIABLE x",
          "TypeOK == x \\in 0..9",
          "Init == x = 0",
          "Next == x' = (x + 1) % 10",
          "DivInv == (x \\div 3) * 3 + (x % 3) = x",
          "ChooseInv == (CHOOSE y \\in 0..9 : y = x) = x",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANTS TypeOK DivInv ChooseInv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline-emit deadlock caught in batch loop",
      ws: inlineSpec(
        "E2BatchDeadlock",
        [
          "EXTENDS Naturals",
          "VARIABLES x, y",
          "TypeOK == x \\in 0..4 /\\ y \\in 0..4",
          "Init == x = 0 /\\ y = 0",
          "Next == (x < 4 /\\ x' = x + 1 /\\ UNCHANGED y) \\/ (y < 4 /\\ y' = y + 1 /\\ UNCHANGED x)",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK TRUE\n",
      ),
      opts: { checkDeadlock: true },
      expect: { status: "deadlock" },
    },
    {
      label: "inline-emit self-loop counting",
      ws: inlineSpec(
        "E2SelfLoop",
        [
          "EXTENDS Naturals",
          "VARIABLE x",
          "TypeOK == x \\in 0..4",
          "Init == x = 0",
          "Next == x' = x \\/ x' = (x + 1) % 5",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline-emit mult>1 nondet duplicate successors",
      ws: inlineSpec(
        "E2Mult",
        [
          "EXTENDS Naturals",
          "VARIABLE x",
          "TypeOK == x \\in 0..4",
          "Init == x = 0",
          "Next == \\E k \\in 1..5 : x' = (x + (k \\div 5)) % 5",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline-emit L=2 (w128) parity",
      ws: inlineSpec(
        "E2Lane2",
        [
          "EXTENDS Naturals",
          "VARIABLES s1, s2",
          "D == 1..40",
          "TypeOK == s1 \\subseteq D /\\ s2 \\subseteq D",
          "Init == s1 = {} /\\ s2 = {}",
          "Flip1 == \\E k \\in {1, 20, 40} : s1' = (IF k \\in s1 THEN s1 \\ {k} ELSE s1 \\cup {k}) /\\ UNCHANGED s2",
          "Flip2 == \\E k \\in {1, 20, 40} : s2' = (IF k \\in s2 THEN s2 \\ {k} ELSE s2 \\cup {k}) /\\ UNCHANGED s1",
          "Next == Flip1 \\/ Flip2",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline-emit L=4 (w256) parity",
      ws: inlineSpec(
        "E2Lane4",
        [
          "EXTENDS Naturals",
          "VARIABLES s1, s2, s3, s4",
          "D == 1..40",
          "TypeOK == s1 \\subseteq D /\\ s2 \\subseteq D /\\ s3 \\subseteq D /\\ s4 \\subseteq D",
          "Init == s1 = {} /\\ s2 = {} /\\ s3 = {} /\\ s4 = {}",
          "F1 == s1' = (IF 1 \\in s1 THEN s1 \\ {1} ELSE s1 \\cup {1}) /\\ UNCHANGED <<s2, s3, s4>>",
          "F2 == s2' = (IF 2 \\in s2 THEN s2 \\ {2} ELSE s2 \\cup {2}) /\\ UNCHANGED <<s1, s3, s4>>",
          "F3 == s3' = (IF 3 \\in s3 THEN s3 \\ {3} ELSE s3 \\cup {3}) /\\ UNCHANGED <<s1, s2, s4>>",
          "F4 == s4' = (IF 4 \\in s4 THEN s4 \\ {4} ELSE s4 \\cup {4}) /\\ UNCHANGED <<s1, s2, s3>>",
          "Next == F1 \\/ F2 \\/ F3 \\/ F4",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline-emit L=8 (w512) parity",
      ws: inlineSpec(
        "E2Lane8",
        [
          "EXTENDS Naturals",
          "VARIABLES s1, s2, s3, s4, s5, s6, s7",
          "D == 1..40",
          "TypeOK == s1 \\subseteq D /\\ s2 \\subseteq D /\\ s3 \\subseteq D /\\ s4 \\subseteq D /\\ s5 \\subseteq D /\\ s6 \\subseteq D /\\ s7 \\subseteq D",
          "Init == s1 = {} /\\ s2 = {} /\\ s3 = {} /\\ s4 = {} /\\ s5 = {} /\\ s6 = {} /\\ s7 = {}",
          "F1 == s1' = (IF 1 \\in s1 THEN s1 \\ {1} ELSE s1 \\cup {1}) /\\ UNCHANGED <<s2, s3, s4, s5, s6, s7>>",
          "F2 == s2' = (IF 2 \\in s2 THEN s2 \\ {2} ELSE s2 \\cup {2}) /\\ UNCHANGED <<s1, s3, s4, s5, s6, s7>>",
          "F3 == s3' = (IF 3 \\in s3 THEN s3 \\ {3} ELSE s3 \\cup {3}) /\\ UNCHANGED <<s1, s2, s4, s5, s6, s7>>",
          "F4 == s4' = (IF 4 \\in s4 THEN s4 \\ {4} ELSE s4 \\cup {4}) /\\ UNCHANGED <<s1, s2, s3, s5, s6, s7>>",
          "F5 == s5' = (IF 5 \\in s5 THEN s5 \\ {5} ELSE s5 \\cup {5}) /\\ UNCHANGED <<s1, s2, s3, s4, s6, s7>>",
          "F6 == s6' = (IF 6 \\in s6 THEN s6 \\ {6} ELSE s6 \\cup {6}) /\\ UNCHANGED <<s1, s2, s3, s4, s5, s7>>",
          "F7 == s7' = (IF 7 \\in s7 THEN s7 \\ {7} ELSE s7 \\cup {7}) /\\ UNCHANGED <<s1, s2, s3, s4, s5, s6>>",
          "Next == F1 \\/ F2 \\/ F3 \\/ F4 \\/ F5 \\/ F6 \\/ F7",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "symmetry + CONSTRAINT bypasses inline-emit",
      ws: inlineSpec(
        "E2SymConsBypass",
        [
          "EXTENDS Naturals, TLC",
          "CONSTANT Procs",
          "VARIABLE busy",
          "Perms == Permutations(Procs)",
          "Init == busy = [p \\in Procs |-> FALSE]",
          "Next == \\E p \\in Procs : ~busy[p] /\\ busy' = [busy EXCEPT ![p] = TRUE]",
          "Cons == \\E p \\in Procs : ~busy[p]",
          "Inv == busy \\in [Procs -> BOOLEAN]",
        ].join("\n"),
        [
          "INIT Init",
          "NEXT Next",
          "CONSTRAINT Cons",
          "INVARIANT Inv",
          "CONSTANT Procs = {p1, p2, p3}",
          "SYMMETRY Perms",
          "CHECK_DEADLOCK FALSE",
        ].join("\n"),
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "table grow boundary: GameOfLife(4)",
      ws: {
        ...readExample("fast-suite/GameOfLife", "GameOfLife.tla"),
        config: "CONSTANT N = 4\nINVARIANT TypeOK\nSPECIFICATION Spec\nCHECK_DEADLOCK FALSE\n",
      },
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
  ];
  for (const tc of e2Cases) {
    assertParity(tc.label, tc.ws, tc.opts ?? {}, tc.expect ?? {});
  }
}

log("\n=== 10. E3 tests (constraint inline-emit, inline seq ops, WASM-local sync) ===");
{
  const e3Cases = [
    {
      label: "constraint inline-emit filtered state violates invariant",
      ws: inlineSpec(
        "E3ConsFilteredViol",
        [
          "EXTENDS Naturals",
          "VARIABLES a, b",
          "TypeOK == a \\in 0..4 /\\ b \\in 0..4",
          "Init == a = 0 /\\ b = 0",
          "IncA == a < 4 /\\ a' = a + 1 /\\ UNCHANGED b",
          "IncB == b < 4 /\\ b' = b + 1 /\\ UNCHANGED a",
          "Next == IncA \\/ IncB",
          "Cons == a + b <= 4",
          "Inv == a + b <= 4",
        ].join("\n"),
        "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "invariant", usedBitpack: false },
    },
    {
      label: "constraint inline-emit mixed skip_cons=true/false actions",
      ws: inlineSpec(
        "E3ConsMixedSkip",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES clk, q, flag",
          "TypeOK == clk \\in 0..5 /\\ q \\in Seq(1..3) /\\ Len(q) <= 3 /\\ flag \\in BOOLEAN",
          "Init == clk = 0 /\\ q = <<>> /\\ flag = FALSE",
          "Push == Len(q) < 3 /\\ q' = Append(q, (clk % 3) + 1) /\\ UNCHANGED <<clk, flag>>",
          "Pop == q # <<>> /\\ q' = Tail(q) /\\ flag' = ~flag /\\ UNCHANGED clk",
          "Tick == clk < 5 /\\ clk' = clk + 1 /\\ UNCHANGED <<q, flag>>",
          "Next == Push \\/ Pop \\/ Tick",
          "Cons == clk <= 3",
          "Inv == TypeOK /\\ (flag \\in BOOLEAN)",
        ].join("\n"),
        "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "constraint inline-emit deadlock check with all filtered",
      ws: inlineSpec(
        "E3ConsDeadlock",
        [
          "EXTENDS Naturals",
          "VARIABLE x",
          "TypeOK == x \\in 0..3",
          "Init == x = 0",
          "Next == x' = x + 1",
          "Cons == x <= 1",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANT Inv\nCHECK_DEADLOCK TRUE\n",
      ),
      opts: { checkDeadlock: true },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline seq Tail(<<>>) underflow bail",
      ws: inlineSpec(
        "E3SeqTailEmpty",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES q, s",
          "TypeOK == q \\in Seq(1..2) /\\ Len(q) <= 2 /\\ s \\in 0..1",
          "Init == q = <<>> /\\ s = 0",
          "Bad == s = 0 /\\ s' = 1 /\\ q' = Tail(q)",
          "Next == Bad",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
    },
    {
      label: "inline seq Append past capacity bail",
      ws: inlineSpec(
        "E3SeqAppendCap",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES q, s",
          "TypeOK == q \\in Seq(1..2) /\\ Len(q) <= 2 /\\ s \\in 0..1",
          "Init == q = <<1, 2>> /\\ s = 0",
          "Bad == s = 0 /\\ s' = 1 /\\ q' = Append(q, 1)",
          "Next == Bad",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
    },
    {
      label: "inline seq non-patch oa conflict bail",
      ws: inlineSpec(
        "E3SeqConflict",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES q, s",
          "TypeOK == q \\in Seq(1..2) /\\ Len(q) <= 2 /\\ s \\in 0..1",
          "Init == q = <<1, 2>> /\\ s = 0",
          "Bad == s = 0 /\\ s' = 1 /\\ q' = <<1>> /\\ q' = Tail(q)",
          "Next == Bad",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
    },
    {
      label: "inline seq patch vs unassigned oa bail",
      ws: inlineSpec(
        "E3SeqNextUnassigned",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES q, r",
          "TypeOK == q \\in Seq(1..2) /\\ Len(q) <= 2 /\\ r \\in Seq(1..2) /\\ Len(r) <= 2",
          "Init == q = <<1>> /\\ r = <<>>",
          "Step == Len(q) = 1 /\\ r' = Tail(q') /\\ q' = Append(q, 2)",
          "Next == Step",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
    },
    {
      label: "inline seq self-aliasing q'=Tail(q) and Append(Tail(q), x)",
      ws: inlineSpec(
        "E3SeqSelfAlias",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES q, m",
          "TypeOK == q \\in Seq(1..3) /\\ Len(q) <= 4 /\\ m \\in [1..3 -> 0..3]",
          "Init == q = <<1, 2, 3>> /\\ m = [i \\in 1..3 |-> 0]",
          "Rot == q # <<>> /\\ q' = Append(Tail(q), Head(q)) /\\ m' = [m EXCEPT ![Head(q)] = (@ + 1) % 4]",
          "Drop == Len(q) > 1 /\\ q' = Tail(q) /\\ UNCHANGED m",
          "Add == Len(q) < 4 /\\ q' = Append(q, 2) /\\ UNCHANGED m",
          "Next == Rot \\/ Drop \\/ Add",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline seq from_layout != to_layout (copy, tail, append)",
      ws: inlineSpec(
        "E3SeqCrossLayout",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES q, r",
          "TypeOK == q \\in Seq(1..2) /\\ Len(q) <= 2 /\\ r \\in Seq(1..3) /\\ Len(r) <= 3",
          "Init == q = <<1, 2>> /\\ r = <<>>",
          "CopyQR == r' = q /\\ UNCHANGED q",
          "AppendQR == r' = Append(q, 3) /\\ UNCHANGED q",
          "TailQR == q # <<>> /\\ r' = Tail(q) /\\ UNCHANGED q",
          "Next == CopyQR \\/ AppendQR \\/ TailQR",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline seq from_layout != to_layout overflow bail",
      ws: inlineSpec(
        "E3SeqCrossOverflow",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES q, r",
          "TypeOK == q \\in Seq(1..3) /\\ Len(q) <= 3 /\\ r \\in Seq(1..2) /\\ Len(r) <= 2",
          "Init == q = <<1, 2, 3>> /\\ r = <<>>",
          "CopyQR == r' = q /\\ UNCHANGED q",
          "Next == CopyQR",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
    },
    {
      label: "inline seq L=2 (w128) cross-lane parity",
      ws: inlineSpec(
        "E3SeqLane2",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES s, q, r",
          "TypeOK == s \\subseteq 1..40 /\\ q \\in Seq(1..7) /\\ Len(q) <= 5 /\\ r \\in Seq(1..7) /\\ Len(r) <= 5",
          "Init == s = {} /\\ q = <<1, 2, 3>> /\\ r = <<>>",
          "Shift == q # <<>> /\\ Len(r) < 5 /\\ q' = Tail(q) /\\ r' = Append(r, Head(q)) /\\ s' = s \\cup {Head(q)}",
          "Back == r # <<>> /\\ Len(q) < 5 /\\ r' = Tail(r) /\\ q' = Append(q, Head(r)) /\\ UNCHANGED s",
          "Next == Shift \\/ Back",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline seq L=4 (w256) cross-lane parity",
      ws: inlineSpec(
        "E3SeqLane4",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES s1, s2, q, r",
          "D == 1..60",
          "TypeOK == s1 \\subseteq D /\\ s2 \\subseteq D /\\ q \\in Seq(1..7) /\\ Len(q) <= 4 /\\ r \\in Seq(1..7) /\\ Len(r) <= 4",
          "Init == s1 = {} /\\ s2 = {} /\\ q = <<1, 2, 3>> /\\ r = <<>>",
          "Shift == q # <<>> /\\ Len(r) < 4 /\\ q' = Tail(q) /\\ r' = Append(r, Head(q)) /\\ s1' = s1 \\cup {Head(q)} /\\ UNCHANGED s2",
          "Back == r # <<>> /\\ Len(q) < 4 /\\ r' = Tail(r) /\\ q' = Append(q, Head(r)) /\\ s2' = s2 \\cup {Head(r)} /\\ UNCHANGED s1",
          "Next == Shift \\/ Back",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "mixed WASM-locals + EXCEPT + patch_bit_set_dyn + host_eval + emit loop",
      ws: inlineSpec(
        "E3MixedSync",
        [
          "EXTENDS Naturals, Sequences",
          "VARIABLES m, s, q, x",
          "TypeOK == m \\in [1..3 -> 0..3] /\\ s \\subseteq 1..4 /\\ q \\in Seq(1..3) /\\ Len(q) <= 3 /\\ x \\in 0..3",
          "Init == m = [i \\in 1..3 |-> 0] /\\ s = {} /\\ q = <<1>> /\\ x = 0",
          "Step == \\E v \\in 1..3 :",
          "  LET picked == CHOOSE y \\in 1..3 : y = v IN",
          "    /\\ x' = picked",
          "    /\\ s' = s \\cup {picked}",
          "    /\\ m' = [m EXCEPT ![picked] = (@ + 1) % 4]",
          "    /\\ q' = IF Len(q) < 3 THEN Append(q, picked) ELSE Tail(q)",
          "Next == Step",
          "Inv == TypeOK",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
  ];
  for (const tc of e3Cases) {
    assertParity(tc.label, tc.ws, tc.opts ?? {}, tc.expect ?? {});
  }
}

log("\n=== 11. T1653 tests (browser >4 KiB async JIT, inline div/mod/fcn/except, impl-act, SYMMETRY) ===");
{
  // 1) Simulated Chrome/V8 browser main-thread 4 KiB sync compile limit:
  //    sync model.check() falls back safely; ensureJitAsync()/checkAsync() recovers full JIT.
  const OrigModule = WebAssembly.Module;
  const philWs = readExample("fast-suite/Philosophers", "Philosophers.tla", "Philosophers.cfg");
  const lamportWs = readExample(
    "tlaplus-examples/lamport_mutex",
    "MCLamportMutex.tla",
    "MCLamportMutex.cfg",
  );
  const browserTiger = await loadTigerTla(baseMod);
  let blockedCalls = 0;
  function BrowserMainThreadModule(bytes) {
    const view = bytes instanceof ArrayBuffer ? new Uint8Array(bytes) : bytes;
    if (view.byteLength > 4096) {
      blockedCalls++;
      throw new RangeError(
        `WebAssembly.Module(): Wasm code generation disallowed on main thread (>4096 B: ${view.byteLength})`,
      );
    }
    return new OrigModule(bytes);
  }
  BrowserMainThreadModule.imports = OrigModule.imports;
  BrowserMainThreadModule.exports = OrigModule.exports;
  BrowserMainThreadModule.customSections = OrigModule.customSections;
  WebAssembly.Module = BrowserMainThreadModule;
  try {
    const mPhil = browserTiger.prepare(philWs);
    try {
      const syncRes = mPhil.check({ checkDeadlock: false });
      assert.equal(syncRes.status, "ok");
      assert.equal(syncRes.distinct, 128889);
      assert.equal(syncRes.used_bitpack, false, "sync >4 KiB must fall back under browser cap");
      assert.ok(blockedCalls >= 1, "expected browser 4 KiB sync compile trap to trigger");

      const attached = await mPhil.ensureJitAsync({ checkDeadlock: false });
      assert.equal(attached, true, "ensureJitAsync must recover after sync block");
      const asyncRes = await mPhil.checkAsync({ checkDeadlock: false });
      assert.equal(asyncRes.status, "ok");
      assert.equal(asyncRes.distinct, 128889);
      assert.equal(asyncRes.generated, 524551);
      assert.equal(asyncRes.used_bitpack, true, "checkAsync must run compiled JIT");
    } finally {
      mPhil.close();
    }

    // One-shot TigerTla.checkAsync on >4 KiB MCLamportMutex (~70 KiB module).
    const lampAsync = await browserTiger.checkAsync(lamportWs, {});
    assert.equal(lampAsync.status, "ok");
    assert.equal(lampAsync.distinct, 724274);
    assert.equal(lampAsync.generated, 2729079);
    assert.equal(lampAsync.used_bitpack, true, "TigerTla.checkAsync must use JIT for >4 KiB spec");
    log(
      `  PASS browser >4 KiB async JIT: blockedSync=${blockedCalls}, ` +
        `Philosophers(5) async jit=true, MCLamportMutex async jit=true`,
    );
  } finally {
    WebAssembly.Module = OrigModule;
  }

  // 2) Inline Euclidean div/mod, dense/keyed fcn_index & except_update, implied actions, SYMMETRY.
  const t1653Cases = [
    {
      label: "inline div/mod negative + MIN_I32 boundary parity",
      ws: inlineSpec(
        "T1653DivModEdge",
        [
          "EXTENDS Integers",
          "VARIABLES x, q, r",
          "TypeOK == x \\in -9..9 /\\ q \\in -9..9 /\\ r \\in 0..4",
          "Init == x = -9 /\\ q = -3 /\\ r = 0",
          "Next == x < 9 /\\ x' = x + 1 /\\ q' = (x + 1) \\div 3 /\\ r' = (x + 1) % 3",
          "Inv == TypeOK /\\ 3 * q + r = x /\\ r >= 0 /\\ r < 3",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline dense + keyed fcn_index & except_update",
      ws: inlineSpec(
        "T1653FcnExcept",
        [
          "EXTENDS Naturals",
          "CONSTANT Nodes",
          "VARIABLES arr, keyed, idx",
          "TypeOK == arr \\in [1..4 -> 0..5] /\\ keyed \\in [Nodes -> 0..3] /\\ idx \\in 1..4",
          "Init == arr = [i \\in 1..4 |-> 0] /\\ keyed = [n \\in Nodes |-> 0] /\\ idx = 1",
          "Step == \\E n \\in Nodes : \\E i \\in 1..4 :",
          "  /\\ idx' = i",
          "  /\\ arr' = [arr EXCEPT ![i] = (arr[i] + keyed[n] + 1) % 6]",
          "  /\\ keyed' = [keyed EXCEPT ![n] = (keyed[n] + 1) % 4]",
          "Next == Step",
          "Inv == TypeOK /\\ arr[idx] <= 5",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT Nodes = {n1, n2, n3}\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline implied action pass (batch + inline-emit)",
      ws: inlineSpec(
        "T1653ImplPass",
        [
          "EXTENDS Naturals",
          "VARIABLES x, y",
          "TypeOK == x \\in 0..15 /\\ y \\in 0..15",
          "Init == x = 0 /\\ y = 0",
          "Next == (x' = (x + 1) % 16 /\\ y' = y) \\/ (y' = (y + 1) % 16 /\\ x' = x) \\/ (x' = x /\\ y' = y)",
          "StepOk == [][x' \\in 0..15 /\\ y' \\in 0..15]_<<x, y>>",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY StepOk\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "inline implied action violation on miss",
      ws: inlineSpec(
        "T1653ImplMissFail",
        [
          "EXTENDS Naturals",
          "VARIABLE x",
          "TypeOK == x \\in 0..10",
          "Init == x = 0",
          "Next == x < 10 /\\ x' = x + 1",
          "SmallStep == [][x' <= 5]_x",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY SmallStep\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "action_property" },
    },
    {
      label: "inline implied action violation on revisit (hit) transition",
      ws: inlineSpec(
        "T1653ImplHitFail",
        [
          "EXTENDS Naturals",
          "VARIABLE x",
          "TypeOK == x \\in 0..4",
          "Init == x = 0",
          "Next == x' = (x + 1) % 5",
          "Mono == [][x' >= x]_x",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY Mono\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "action_property" },
    },
    {
      label: "inline implied action + CONSTRAINT pass and violation",
      ws: inlineSpec(
        "T1653ImplCons",
        [
          "EXTENDS Naturals",
          "VARIABLES x, y",
          "TypeOK == x \\in 0..8 /\\ y \\in 0..8",
          "Init == x = 0 /\\ y = 0",
          "Next == (x < 8 /\\ x' = x + 1 /\\ y' = y) \\/ (y < 8 /\\ y' = y + 1 /\\ x' = x)",
          "Cons == x + y <= 6",
          "Prop == [][x' + y' <= 7]_<<x, y>>",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCONSTRAINT Cons\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "WASM SYMMETRY S4 L=1 (enum + subset)",
      ws: inlineSpec(
        "T1653SymL1",
        [
          "EXTENDS Naturals, TLC",
          "CONSTANT P",
          "VARIABLES f, s, owner",
          "Perms == Permutations(P)",
          "TypeOK == f \\in [P -> 0..3] /\\ s \\subseteq P /\\ owner \\in P",
          "Init == f = [p \\in P |-> 0] /\\ s = {} /\\ owner = CHOOSE p \\in P : TRUE",
          "Next == \\E p \\in P :",
          "  /\\ f' = [f EXCEPT ![p] = (f[p] + 1) % 4]",
          "  /\\ s' = IF p \\in s THEN s \\ {p} ELSE s \\cup {p}",
          "  /\\ owner' = p",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCONSTANT P = {p1, p2, p3, p4}\nSYMMETRY Perms\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "WASM SYMMETRY S3 L=2 (w128 with seq + enum)",
      ws: inlineSpec(
        "T1653SymL2",
        [
          "EXTENDS Naturals, Sequences, TLC",
          "CONSTANT P",
          "VARIABLES pad, q, f",
          "Perms == Permutations(P)",
          "TypeOK == pad \\subseteq 1..50 /\\ q \\in Seq(P) /\\ Len(q) <= 3 /\\ f \\in [P -> 0..3]",
          "Init == pad = {} /\\ q = <<>> /\\ f = [p \\in P |-> 0]",
          "Push == \\E p \\in P : Len(q) < 3 /\\ q' = Append(q, p) /\\ f' = [f EXCEPT ![p] = (f[p] + 1) % 4] /\\ UNCHANGED pad",
          "Pop == q # <<>> /\\ q' = Tail(q) /\\ UNCHANGED <<pad, f>>",
          "Next == Push \\/ Pop",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCONSTANT P = {p1, p2, p3}\nSYMMETRY Perms\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "ok", usedBitpack: true },
    },
    {
      label: "WASM SYMMETRY S3 L=4 (w256) + INVARIANT violation",
      ws: inlineSpec(
        "T1653SymL4Viol",
        [
          "EXTENDS Naturals, TLC",
          "CONSTANT P",
          "VARIABLES s1, s2, s3, f",
          "Perms == Permutations(P)",
          "TypeOK == s1 \\subseteq 1..50 /\\ s2 \\subseteq 1..50 /\\ s3 \\subseteq 1..50 /\\ f \\in [P -> 0..4]",
          "Init == s1 = {} /\\ s2 = {} /\\ s3 = {} /\\ f = [p \\in P |-> 0]",
          "Next == \\E p \\in P : f[p] < 4 /\\ f' = [f EXCEPT ![p] = f[p] + 1] /\\ UNCHANGED <<s1, s2, s3>>",
          "Inv == TypeOK /\\ \\A p \\in P : f[p] < 3",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT P = {p1, p2, p3}\nSYMMETRY Perms\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "invariant" },
    },
    {
      label: "WASM SYMMETRY S3 + implied action violation",
      ws: inlineSpec(
        "T1653SymImplViol",
        [
          "EXTENDS Naturals, TLC",
          "CONSTANT P",
          "VARIABLE f",
          "Perms == Permutations(P)",
          "TypeOK == f \\in [P -> 0..3]",
          "Init == f = [p \\in P |-> 0]",
          "Next == \\E p \\in P : f' = [f EXCEPT ![p] = (f[p] + 1) % 4]",
          "NoWrap == [][\\A p \\in P : f'[p] >= f[p]]_f",
        ].join("\n"),
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY NoWrap\nCONSTANT P = {p1, p2, p3}\nSYMMETRY Perms\nCHECK_DEADLOCK FALSE\n",
      ),
      opts: { checkDeadlock: false },
      expect: { status: "action_property" },
    },
  ];
  for (const tc of t1653Cases) {
    assertParity(tc.label, tc.ws, tc.opts ?? {}, tc.expect ?? {});
  }
}

log("\nALL wasm_jit_test.mjs CHECKS PASSED!");
