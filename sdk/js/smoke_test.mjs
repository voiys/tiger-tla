import assert from "node:assert/strict";
import fs from "node:fs";
import { loadTigerTla, TraceSession } from "./tiger-tla-core.mjs";

const wasmPath = new URL("./tiger-tla-core.wasm", import.meta.url);
const mod = new WebAssembly.Module(fs.readFileSync(wasmPath));
assert.equal(WebAssembly.Module.imports(mod).length, 0, "wasm-core must have 0 host imports");

const ttla = await loadTigerTla();
assert.equal(ttla.abiVersion, 1);

const model = ttla.prepare({
  root: {
    name: "Counter",
    source: [
      "---- MODULE Counter ----",
      "EXTENDS Naturals",
      "VARIABLE x",
      "Init == x = 0",
      "Next == x < 3 /\\ x' = x + 1",
      "Inv == x <= 3",
      "====",
    ].join("\n"),
  },
  config: "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
});

const chk = model.check({ maxStates: 100, maxBytes: 16 * 1024 * 1024 });
assert.equal(chk.status, "ok");
assert.equal(chk.distinct, 4);
assert.equal(chk.trace_itf, null);

const meta = model.metadata();
assert.equal(meta.kind, "metadata");
assert.equal(meta.module, "Counter");
assert.deepEqual(meta.variables, ["x"]);
assert.deepEqual(meta.invariants, ["Inv"]);

const viol = ttla.check({
  root: {
    name: "CounterBad",
    source: [
      "---- MODULE CounterBad ----",
      "EXTENDS Naturals",
      "VARIABLE x",
      "Init == x = 0",
      "Inc == x < 3 /\\ x' = x + 1",
      "Next == Inc",
      "Small == x < 2",
      "====",
    ].join("\n"),
  },
  config: "INIT Init\nNEXT Next\nINVARIANT Small\nCHECK_DEADLOCK FALSE\n",
});
assert.equal(viol.status, "invariant");
assert.equal(viol.violated_name, "Small");
assert.ok(viol.trace_itf && viol.trace_itf["#meta"].format === "ITF");
assert.deepEqual(viol.trace_itf.vars, ["x"]);
assert.equal(viol.trace_itf.states.length, 3);
assert.deepEqual(viol.trace_itf.states[2].x, { "#bigint": "2" });

const sess = model.startTraceSession({ maxBytes: 8 * 1024 * 1024 });
assert.throws(() => model.close(), { code: -4, message: /busy/ });
assert.equal(model.closed, false);
assert.equal(sess.push({ x: 0 }).status, "ok");
assert.equal(sess.push({ x: 1 }).status, "ok");
const bad = sess.push({ x: 99 });
assert.equal(bad.status, "diverged");
assert.equal(bad.kind, "step");
assert.equal(bad.step, 3);
assert.equal(bad.diverged_line, 3);
assert.ok(Array.isArray(bad.diffs) && bad.diffs.length > 0);
sess.reset();
const ok0 = sess.push({ x: 0 });
assert.deepEqual(ok0, {
  schema_version: 1,
  kind: "step",
  status: "ok",
  exit_code: 0,
  step: 1,
  candidates: 1,
  hidden_steps_used: 0,
  stutter_count: 0,
  diverged_line: 0,
  message: null,
  violated_invariant: null,
  matched_prefix: null,
  diffs: [],
  candidate_actions: [],
});
// Large (>4 KiB) padded JSON observation exercises scratch-buffer growth + UTF-8 fallback.
const ok1 = sess.push(`${" ".repeat(4500)}{"x":1}`);
assert.equal(ok1.status, "ok");
assert.equal(ok1.step, 2);
const fin = sess.finish();
assert.equal(fin.status, "ok");
assert.equal(fin.states_matched, 2);

// Non-ASCII UTF-8 string value through fast push path.
const utfModel = ttla.prepare({
  root: {
    name: "UtfSmoke",
    source: [
      "---- MODULE UtfSmoke ----",
      "VARIABLE s",
      'Init == s = "héllo-λ"',
      'Next == s\' = "world-✓"',
      "====",
    ].join("\n"),
  },
  config: "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
});
const utfSess = utfModel.startTraceSession();
assert.equal(utfSess.push({ s: "héllo-λ" }).status, "ok");
assert.equal(utfSess.push({ s: "world-✓" }).status, "ok");
assert.equal(utfSess.finish().states_matched, 2);
utfSess.close();
utfModel.close();

assert.throws(() => model.close(), { code: -4 });
sess.close();
sess.close();
const next = model.startTraceSession();
assert.throws(() => model.close(), { code: -4 });
next.close();
model.close();
model.close();
assert.equal(model.closed, true);

const obs = ttla.observe(
  {
    root: {
      name: "ObsSmoke",
      source: [
        "---- MODULE ObsSmoke ----",
        "EXTENDS Naturals",
        "VARIABLES x, y, ghost",
        "Init == x = 0 /\\ y = 0 /\\ ghost = 0",
        "Next == x < 2 /\\ x' = x + 1 /\\ y' = x' /\\ ghost' = x'",
        "====",
      ].join("\n"),
    },
    config: "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
  },
  {
    schema: ["x"],
    loggableFields: ["x", "y"],
    badTraces: ['{"x":0,"y":0,"ghost":0}\n{"x":1,"y":9,"ghost":9}\n'],
    legalTraces: ['{"x":0,"y":0,"ghost":0}\n{"x":1,"y":1,"ghost":1}\n'],
  },
);
assert.equal(obs.kind, "observe");
assert.equal(obs.status, "ambiguous_fixable");
assert.equal(obs.ambiguous, true);
assert.deepEqual(obs.minimal_field_sets, [["y"]]);
assert.deepEqual(obs.recommended_schemas, [["x", "y"]]);

// Raw ABI callers must get the same protection even without the JS lease.
const raw = new WebAssembly.Instance(mod).exports;
const request = new TextEncoder().encode(JSON.stringify({
  root: {
    name: "Lease",
    source: "---- MODULE Lease ----\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====",
  },
  config: "INIT Init\nNEXT Next\n",
}));
const ptr = raw.wasm_alloc(request.length) >>> 0;
const out = raw.wasm_alloc(4) >>> 0;
new Uint8Array(raw.memory.buffer, ptr, request.length).set(request);
assert.equal(raw.wasm_prepare_v1(ptr, request.length, out, 0), 0);
const parent = new Uint32Array(raw.memory.buffer, out, 1)[0];
assert.equal(raw.wasm_session_create_v1(parent, 0, 0, out), 0);
const child = new Uint32Array(raw.memory.buffer, out, 1)[0];
assert.equal(raw.wasm_model_free_v1(parent), -4);
assert.equal(raw.wasm_session_reset_v1(child), 0);
raw.wasm_session_free_v1(child);
assert.equal(raw.wasm_model_free_v1(parent), 0);
raw.wasm_free(out, 4);
raw.wasm_free(ptr, request.length);

// A wasm32 i32 result can have its high bit set. No 2 GiB allocation is required.
const high = new TraceSession({
  wasm_alloc: () => -16,
  wasm_session_finish_v1: (_, desc) => {
    assert.equal(desc, 0xfffffff0);
    return -2;
  },
  wasm_free: (desc) => assert.equal(desc, 0xfffffff0),
  wasm_session_free_v1: () => {},
}, 1);
assert.throws(() => high.finish(), { code: -2 });
high.close();

console.log("tiger-tla-core smoke_test.mjs PASSED (0 host imports, check + online TraceSession OK)");
