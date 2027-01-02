/**
 * End-to-end tests for `@tiger-tla/xstate` against `@tiger-tla/core` WASM.
 *
 * Tests all 3 closed-loop pillars:
 *  1. Runtime -> Spec: `createXStateOracle`, `createXStateNdjsonRecorder`, `validateXStateNdjson`,
 *     divergence diagnostics (`XStateDivergenceError`), coverage gates (`XStateCoverageError`),
 *     multi-actor projection, and `session.reset()` reuse.
 *  2. Spec -> Runtime: `model.check().trace_itf` -> `traceToXStatePlan` -> `@statelyai/test/paths`
 *     `replayTest()` + `replayWithClock()` with `SimulatedClock` (incl. `after` delayed timeouts).
 *  3. Structural Drift: `machineToJSON()` -> `checkMachineDrift(json, model)` + `machineToTlaSkeleton`.
 *
 * Can run standalone with mock/minimal actors OR with real `xstate@6` + `@statelyai/test`
 * when resolved via NODE_PATH / installed dependencies.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import { loadTigerTla } from "../js/tiger-tla-core.mjs";
import {
  XStateCoverageError,
  XStateDivergenceError,
  checkMachineDrift,
  createXStateNdjsonRecorder,
  createXStateOracle,
  decodeItfValue,
  extractMachineStructure,
  machineToTlaSkeleton,
  replayWithClock,
  traceToXStatePlan,
  validateXStateNdjson,
} from "./index.mjs";

const wasmPath = process.env.TTLA_WASM || new URL("../js/tiger-tla-core.wasm", import.meta.url);
const wasmBytes = fs.readFileSync(wasmPath);
const ttla = await loadTigerTla(wasmBytes);

const LEASE_TLA = [
  "---- MODULE LeaseMachine ----",
  "EXTENDS Naturals",
  "VARIABLES value, attempts",
  'Init == value = "idle" /\\ attempts = 0',
  'Acquire == value = "idle" /\\ attempts < 2 /\\ value\' = "held" /\\ attempts\' = attempts + 1',
  'Timeout == value = "held" /\\ value\' = "expired" /\\ UNCHANGED attempts',
  'Release == value = "held" /\\ value\' = "idle" /\\ UNCHANGED attempts',
  'Retry == value = "expired" /\\ attempts < 2 /\\ value\' = "idle" /\\ UNCHANGED attempts',
  "Next == Acquire \\/ Timeout \\/ Release \\/ Retry",
  "BoundedAttempts == attempts <= 2",
  'NeverSecondAcquire == ~(value = "held" /\\ attempts = 2)',
  "====",
].join("\n");

const LEASE_CFG_OK = [
  "INIT Init",
  "NEXT Next",
  "INVARIANT BoundedAttempts",
  "CHECK_DEADLOCK FALSE",
].join("\n");

const LEASE_CFG_BUG = [
  "INIT Init",
  "NEXT Next",
  "INVARIANT NeverSecondAcquire",
  "CHECK_DEADLOCK FALSE",
].join("\n");

// ---- 1. Decode ITF values ----
assert.equal(decodeItfValue({ "#bigint": "42" }), 42);
assert.deepEqual(decodeItfValue({ "#set": ["a", "b"] }), ["a", "b"]);
assert.deepEqual(decodeItfValue({ "#tup": [1, { "#bigint": "2" }] }), [1, 2]);
assert.deepEqual(decodeItfValue({ "#map": [["k", { "#bigint": "7" }]] }), { k: 7 });

// ---- 2. Model metadata + trace_itf on CheckResult ----
const okModel = ttla.prepare({
  root: { name: "LeaseMachine", source: LEASE_TLA },
  config: LEASE_CFG_OK,
});
const bugModel = ttla.prepare({
  root: { name: "LeaseMachine", source: LEASE_TLA },
  config: LEASE_CFG_BUG,
});

try {
  const meta = okModel.metadata();
  assert.equal(meta.module, "LeaseMachine");
  assert.deepEqual([...meta.variables].sort(), ["attempts", "value"]);
  assert.deepEqual(meta.actions, ["Acquire", "Release", "Retry", "Timeout"]);
  assert.deepEqual(meta.invariants, ["BoundedAttempts"]);

  const bugChk = bugModel.check();
  assert.equal(bugChk.status, "invariant");
  assert.equal(bugChk.violated_name, "NeverSecondAcquire");
  assert.ok(bugChk.trace_itf !== null, "invariant check must include structured trace_itf");
  assert.equal(bugChk.trace_itf["#meta"].format, "ITF");
  assert.equal(bugChk.trace_itf.states.length, 4);

  const booleanSkel = machineToTlaSkeleton({
    id: "Flags", initial: "idle", states: { idle: {} }, context: { ready: true, done: false },
  });
  assert.match(booleanSkel.tla, /ready = TRUE/);
  assert.match(booleanSkel.tla, /done = FALSE/);
  const flags = ttla.prepare({
    root: { name: booleanSkel.moduleName, source: booleanSkel.tla }, config: booleanSkel.cfg,
  });
  flags.close();

  const opts = { ignoreUnhandled: true };
  const live = createXStateOracle(okModel, opts);
  const recorder = createXStateNdjsonRecorder();
  const root = { id: "lease", sessionId: "x:0" };
  const child = { id: "child", sessionId: "x:1" };
  const snapshot = { status: "active", value: "idle", context: { attempts: 0 } };
  const transition = {
    type: "@xstate.transition", rootId: "x:0", actorRef: root, snapshot,
    actions: [], microsteps: [], eventType: "IGNORE",
  };
  for (const event of [
    { ...transition, eventType: "xstate.init" },
    { ...transition, actorRef: child, snapshot: { ...snapshot } },
    transition,
  ]) {
    live.inspect(event);
    recorder.inspect(event);
  }
  const liveResult = live.finish();
  live.close();
  assert.equal(liveResult.status, "ok");
  assert.equal(liveResult.states_matched, 1);
  assert.deepEqual(recorder.lines.map((s) => JSON.parse(s).unhandled), [false, false, true]);
  assert.deepEqual(validateXStateNdjson(okModel, recorder.toNdjson(), opts), liveResult);
  recorder.inspect({ ...transition, snapshot: { ...snapshot } });
  assert.equal(JSON.parse(recorder.lines.at(-1)).unhandled, false);
  recorder.clear();
  recorder.inspect(transition);
  assert.equal(JSON.parse(recorder.lines[0]).unhandled, false);

  // ---- 3. Runtime -> Spec with real XState v6 (if installed) or synthetic protocol ----
  let xstateMod = null;
  let statelyTestPaths = null;
  try {
    xstateMod = await import("xstate");
    statelyTestPaths = await import("@statelyai/test/paths");
  } catch {
    // Optional peer dependencies not installed in this environment; synthetic check still runs.
  }

  if (xstateMod && statelyTestPaths) {
    process.stdout.write("[xstate_test] running FULL e2e against REAL xstate + @statelyai/test/paths\n");
    const { setup, createActor, SimulatedClock, machineToJSON } = xstateMod;
    const { replayTest } = statelyTestPaths;

    const leaseMachine = setup({
      delays: {
        LEASE_TTL: 5000,
      },
    }).createMachine({
      id: "lease",
      initial: "idle",
      context: { attempts: 0 },
      states: {
        idle: {
          on: {
            ACQUIRE: ({ context }) =>
              context.attempts < 2
                ? { target: "held", context: { attempts: context.attempts + 1 } }
                : undefined,
          },
        },
        held: {
          after: {
            LEASE_TTL: { target: "expired" },
          },
          on: {
            RELEASE: { target: "idle" },
          },
        },
        expired: {
          on: {
            RETRY: ({ context }) =>
              context.attempts < 2 ? { target: "idle" } : undefined,
          },
        },
      },
    });

    // 3a. Live inspect oracle + coverage gate + reset reuse
    const oracle = createXStateOracle(okModel, {
      traceOptions: { requireAllActions: true, requireAllFields: true },
      actionMap: {
        ACQUIRE: "Acquire",
        RELEASE: "Release",
        RETRY: "Retry",
        "xstate.after.LEASE_TTL.lease.held": "Timeout",
      },
    });
    const recorder = createXStateNdjsonRecorder();
    const clock = new SimulatedClock();
    const actor = createActor(leaseMachine, {
      clock,
      inspect: (ev) => {
        oracle.inspect(ev);
        recorder.inspect(ev);
      },
    });
    actor.start();
    actor.send({ type: "ACQUIRE" });
    actor.send({ type: "RELEASE" });
    actor.send({ type: "ACQUIRE" });
    clock.increment(5000);
    // Re-run on a 2nd attempt after retry (adjust spec: attempts < 2, so test Retry before 2nd acquire!)
    actor.stop();

    // Missing Retry action -> assertFinished throws XStateCoverageError!
    assert.throws(() => oracle.assertFinished(), XStateCoverageError);

    // Reset and exercise ALL 4 actions cleanly: Acquire -> Timeout -> Retry -> Acquire -> Release
    oracle.reset();
    recorder.clear();
    const clock2 = new SimulatedClock();
    const actor2 = createActor(leaseMachine, {
      clock: clock2,
      inspect: (ev) => {
        oracle.inspect(ev);
        recorder.inspect(ev);
      },
    });
    actor2.start();
    actor2.send({ type: "ACQUIRE" });
    clock2.increment(5000);
    actor2.send({ type: "RETRY" });
    actor2.send({ type: "ACQUIRE" });
    actor2.send({ type: "RELEASE" });
    actor2.stop();

    const fin = oracle.assertFinished();
    assert.equal(fin.status, "ok");
    assert.deepEqual(fin.covered_actions, ["Acquire", "Release", "Retry", "Timeout"]);
    assert.deepEqual(fin.missing_actions, []);
    oracle.close();

    // Offline NDJSON validation via recorder output
    const ndjson = recorder.toNdjson();
    assert.ok(ndjson.includes('"@xstate.actor"'));
    assert.ok(ndjson.includes('"@xstate.transition"'));
    const offline = validateXStateNdjson(okModel, ndjson, {
      traceOptions: { requireAllActions: true },
      actionMap: {
        ACQUIRE: "Acquire",
        RELEASE: "Release",
        RETRY: "Retry",
        "xstate.after.LEASE_TTL.lease.held": "Timeout",
      },
    });
    assert.equal(offline.status, "ok");

    // 3b. Divergence catches buggy machine immediately on the exact transition
    const buggyMachine = setup({}).createMachine({
      id: "buggyLease",
      initial: "idle",
      context: { attempts: 0 },
      states: {
        idle: {
          on: {
            ACQUIRE: {
              target: "held",
              context: () => ({ attempts: 99 }),
            },
          },
        },
        held: {},
      },
    });
    const divOracle = createXStateOracle(okModel, {
      actionMap: { ACQUIRE: "Acquire" },
    });
    const buggyActor = createActor(buggyMachine, { inspect: divOracle.inspect });
    buggyActor.start();
    buggyActor.send({ type: "ACQUIRE" });
    assert.ok(divOracle.divergence instanceof XStateDivergenceError);
    assert.throws(
      () => divOracle.assertOk(),
      (err) =>
        err instanceof XStateDivergenceError &&
        err.diffs.some((d) => d.variable === "attempts" && d.observed === "99"),
    );
    buggyActor.stop();
    divOracle.close();

    // 3c. Spec -> Runtime: bugModel.check().trace_itf -> replayWithClock + @statelyai/test replayTest()
    const plan = traceToXStatePlan(bugChk, {
      machineId: "lease",
      actionToEvent: (step) => {
        if (step.action === "Acquire") return { event: { type: "ACQUIRE" } };
        if (step.action === "Release") return { event: { type: "RELEASE" } };
        if (step.action === "Retry") return { event: { type: "RETRY" } };
        if (step.action === "Timeout") return { advanceMs: 5000 };
        return null;
      },
    });
    assert.equal(plan.fixture.formatVersion, 2);
    assert.ok(plan.steps.length >= 3);
    assert.ok(plan.toVitestCode().includes('replayTest(machine, fixture'));

    // Replay via replayWithClock and assert every single TLA+ state matches XState snapshot!
    const clockReplay = await replayWithClock(leaseMachine, plan, {
      createActor,
      SimulatedClock,
      assertState: (snap, step) => {
        const expected = "tlaVars" in step ? step.tlaVars : step.vars;
        assert.equal(snap.value, expected.value);
        assert.equal(snap.context.attempts, expected.attempts);
      },
    });
    assert.equal(clockReplay.finalSnapshot.value, "held");
    assert.equal(clockReplay.finalSnapshot.context.attempts, 2);

    // Replay via real @statelyai/test/paths replayTest()!
    const statelyTrace = await replayTest(leaseMachine, plan.fixture, { expect: "pass" });
    assert.ok(statelyTrace.steps.length >= 3);

    // 3d. Structural Drift: machineToJSON(leaseMachine) <-> okModel.metadata()
    const mJson = machineToJSON(leaseMachine);
    const driftOk = checkMachineDrift(mJson, okModel, {
      eventToAction: { ACQUIRE: "Acquire", RELEASE: "Release", RETRY: "Retry" },
      ignoreSpecActions: ["Timeout"],
      specStates: ["idle", "held", "expired"],
    });
    assert.equal(driftOk.ok, true, driftOk.summary);

    const driftBad = checkMachineDrift(mJson, okModel, {
      eventToAction: { ACQUIRE: "Acquire", RELEASE: "Release" },
      ignoreSpecActions: ["Timeout"],
    });
    assert.equal(driftBad.ok, false);
    assert.deepEqual(driftBad.unmappedMachineEvents, ["RETRY"]);
    assert.deepEqual(driftBad.unmappedSpecActions, ["Retry"]);

    // 3e. Skeleton generator produces parseable, checkable TLA+!
    const skel = machineToTlaSkeleton(mJson, { moduleName: "LeaseSkel" });
    const skelChk = ttla.check({
      root: { name: skel.moduleName, source: skel.tla },
      config: skel.cfg,
    });
    assert.equal(skelChk.status, "ok");
    assert.equal(skelChk.distinct, 3);
  } else {
    if (process.env.REQUIRE_REAL_XSTATE === "1") {
      throw new Error("REQUIRE_REAL_XSTATE=1 but xstate / @statelyai/test could not be imported");
    }
    process.stdout.write("[xstate_test] running standalone synthetic protocol test (xstate not installed)\n");
    // Fallback synthetic protocol test when xstate is absent
    const oracle = createXStateOracle(okModel, {
      actionMap: { ACQUIRE: "Acquire", RELEASE: "Release" },
    });
    oracle.inspect({
      type: "@xstate.actor",
      rootId: "x:0",
      id: "lease",
      actorRef: { id: "lease", sessionId: "x:0" },
      snapshot: { status: "active", value: "idle", context: { attempts: 0 } },
    });
    oracle.inspect({
      type: "@xstate.transition",
      rootId: "x:0",
      actorRef: { id: "lease", sessionId: "x:0" },
      eventType: "xstate.init",
      event: { type: "xstate.init" },
      snapshot: { status: "active", value: "idle", context: { attempts: 0 } },
    });
    oracle.inspect({
      type: "@xstate.transition",
      rootId: "x:0",
      actorRef: { id: "lease", sessionId: "x:0" },
      eventType: "ACQUIRE",
      event: { type: "ACQUIRE" },
      snapshot: { status: "active", value: "held", context: { attempts: 1 } },
    });
    oracle.inspect({
      type: "@xstate.transition",
      rootId: "x:0",
      actorRef: { id: "lease", sessionId: "x:0" },
      eventType: "RELEASE",
      event: { type: "RELEASE" },
      snapshot: { status: "active", value: "idle", context: { attempts: 1 } },
    });
    const fin = oracle.assertFinished();
    assert.equal(fin.status, "ok");
    oracle.close();

    const struct = extractMachineStructure({
      id: "lease",
      initial: "idle",
      states: {
        idle: { on: { ACQUIRE: { target: "held" } } },
        held: { on: { RELEASE: { target: "idle" } } },
      },
    });
    assert.deepEqual(struct.atomicStates, ["held", "idle"]);
    assert.deepEqual(struct.events, ["ACQUIRE", "RELEASE"]);
  }
} finally {
  okModel.close();
  bugModel.close();
}

process.stdout.write("tiger-tla-xstate end-to-end tests PASSED\n");
