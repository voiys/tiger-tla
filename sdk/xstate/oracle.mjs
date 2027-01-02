/**
 * Runtime -> Spec bridge for XState v6 (`@xstate.actor` + `@xstate.transition`)
 * backed by `@tiger-tla/core` in-process WASM `TraceSession`.
 */

function refIdentity(ref) {
  if (!ref || typeof ref !== "object") return null;
  const id = typeof ref.id === "string" ? ref.id : "";
  const sessionId = typeof ref.sessionId === "string" ? ref.sessionId : id;
  if (!id && !sessionId) return null;
  return { id: id || sessionId, sessionId: sessionId || id };
}

function defaultProject(ctx) {
  if (!ctx.isRoot) return null;
  const snap = ctx.snapshot;
  if (!snap || typeof snap !== "object") return {};
  const out = {};
  const sctx = snap.context;
  if (sctx && typeof sctx === "object" && !Array.isArray(sctx)) {
    for (const k in sctx) {
      if (Object.prototype.hasOwnProperty.call(sctx, k)) {
        const v = sctx[k];
        if (v !== undefined) out[k] = v;
      }
    }
  }
  if (!Object.prototype.hasOwnProperty.call(out, "value") && snap.value !== undefined) {
    out.value = snap.value;
  }
  return out;
}

function timerActionKeys(event, evType) {
  const keys = [];
  const inner =
    evType === "xstate.timer" && event && typeof event.event === "object" && event.event !== null
      ? event.event
      : null;
  if (inner && typeof inner.type === "string" && inner.type.length > 0) {
    const delay =
      inner.delay !== undefined && inner.delay !== null ? String(inner.delay) : null;
    const stateId =
      typeof inner.stateId === "string" && inner.stateId.length > 0 ? inner.stateId : null;
    if (delay !== null && stateId !== null) keys.push(`${inner.type}.${delay}.${stateId}`);
    if (delay !== null) {
      keys.push(`${inner.type}.${delay}`);
      keys.push(`after.${delay}`);
    }
    keys.push(inner.type);
  }
  if (evType) keys.push(evType);
  return keys;
}

function resolveAction(event, ctx, mapAction, actionMap) {
  if (typeof mapAction === "function") {
    return mapAction(event, ctx);
  }
  const evType = ctx.eventType ?? (event && typeof event.type === "string" ? event.type : null);
  if (!evType) return null;
  if (actionMap) {
    if (evType !== "xstate.timer") {
      return Object.prototype.hasOwnProperty.call(actionMap, evType) ? actionMap[evType] : evType;
    }
    for (const key of timerActionKeys(event, evType)) {
      if (Object.prototype.hasOwnProperty.call(actionMap, key)) {
        return actionMap[key];
      }
    }
  }
  return evType;
}

function formatDiffs(diffs) {
  if (!Array.isArray(diffs) || diffs.length === 0) return "";
  return diffs.map((d) => `  - ${d.variable}: expected ${d.expected}, observed ${d.observed}`).join("\n");
}

export class XStateDivergenceError extends Error {
  constructor(stepResult, inspectionEvent, observation) {
    const evType =
      inspectionEvent?.eventType ??
      inspectionEvent?.event?.type ??
      (observation?.action ? String(observation.action) : "<init>");
    const parts = [
      `TLA+ trace diverged at step ${stepResult.step} on XState event '${evType}' (${stepResult.status})`,
    ];
    if (stepResult.message) parts.push(stepResult.message);
    if (stepResult.violated_invariant) {
      parts.push(`Violated invariant: ${stepResult.violated_invariant}`);
    }
    const diffText = formatDiffs(stepResult.diffs);
    if (diffText) parts.push(`Variable diffs:\n${diffText}`);
    if (Array.isArray(stepResult.candidate_actions) && stepResult.candidate_actions.length > 0) {
      parts.push(`Candidate actions: ${stepResult.candidate_actions.join(", ")}`);
    }
    super(parts.join("\n"));
    this.name = "XStateDivergenceError";
    this.step = stepResult.step;
    this.stepResult = stepResult;
    this.inspectionEvent = inspectionEvent;
    this.observation = observation;
    this.diffs = stepResult.diffs ?? [];
    this.candidateActions = stepResult.candidate_actions ?? [];
  }
}

export class XStateCoverageError extends Error {
  constructor(traceResult) {
    const parts = [traceResult.message || `TLA+ coverage check failed (${traceResult.status})`];
    if (Array.isArray(traceResult.missing_actions) && traceResult.missing_actions.length > 0) {
      parts.push(`Missing actions: ${traceResult.missing_actions.join(", ")}`);
    }
    if (Array.isArray(traceResult.missing_fields) && traceResult.missing_fields.length > 0) {
      parts.push(`Missing fields: ${traceResult.missing_fields.join(", ")}`);
    }
    super(parts.join("\n"));
    this.name = "XStateCoverageError";
    this.traceResult = traceResult;
    this.missingActions = traceResult.missing_actions ?? [];
    this.missingFields = traceResult.missing_fields ?? [];
  }
}

function isUnhandledTransition(ev, prevSnapshot) {
  if (ev.eventType === "xstate.init" || ev.event?.type === "xstate.init") return false;
  if (typeof ev.unhandled === "boolean") return ev.unhandled;
  const noMicrosteps = Array.isArray(ev.microsteps) && ev.microsteps.length === 0;
  const noActions = Array.isArray(ev.actions) && ev.actions.length === 0;
  const sameSnap = prevSnapshot !== undefined && ev.snapshot === prevSnapshot;
  return noMicrosteps && noActions && sameSnap;
}

/**
 * Creates a live in-process TLA+ oracle for XState v6 `createActor(machine, { inspect })`.
 *
 * Consumes `@xstate.actor` (topology + initial snapshot) and `@xstate.transition`
 * (event + snapshot + microsteps) and pushes projected observations directly into
 * `model.startTraceSession(traceOptions)`.
 */
export function createXStateOracle(model, options = {}) {
  const {
    traceOptions = null,
    project = defaultProject,
    mapAction = null,
    actionMap = null,
    ignoreEvents = [],
    ignoreUnhandled = false,
    includeChildActors = false,
    includeStopEvents = false,
    throwOnDiverge = false,
    onDivergence = null,
    retainSteps = true,
  } = options;

  const ignoredSet = new Set(ignoreEvents);
  const session = model.startTraceSession(traceOptions);

  const actors = new Map();
  const steps = [];
  let stepCount = 0;
  let rootSessionId = null;
  let rootActorId = null;
  let pendingInit = null;
  let initPushed = false;
  let divergence = null;

  function isRootActor(sessionId, actorId, eventRootId) {
    if (rootSessionId !== null) {
      if (sessionId && sessionId === rootSessionId) return true;
      if (actorId && rootActorId && actorId === rootActorId && !sessionId) return true;
      return false;
    }
    if (eventRootId && sessionId) return sessionId === eventRootId;
    return true;
  }

  function pushObservation(obs, inspectionEvent) {
    const res = session.push(obs);
    stepCount += 1;
    if (retainSteps) steps.push(res);
    if (res.status !== "ok") {
      const err = new XStateDivergenceError(res, inspectionEvent, obs);
      if (divergence === null) {
        divergence = err;
        if (typeof onDivergence === "function") onDivergence(err);
      }
      if (throwOnDiverge) throw err;
    }
    return res;
  }

  function flushPendingInit() {
    if (pendingInit === null || initPushed) return;
    const saved = pendingInit;
    pendingInit = null;
    initPushed = true;
    const state = project(saved.ctx);
    if (state != null) {
      pushObservation({ state }, saved.ev);
    }
  }

  function handleActorEvent(ev) {
    const ref = refIdentity(ev.actorRef);
    const parent = refIdentity(ev.parentRef);
    const id = typeof ev.id === "string" && ev.id.length > 0 ? ev.id : ref?.id ?? "root";
    const sessionId = ref?.sessionId ?? (typeof ev.rootId === "string" && !parent ? ev.rootId : id);
    const isRoot = !parent && (rootSessionId === null || sessionId === rootSessionId);
    if (isRoot) {
      rootSessionId = typeof ev.rootId === "string" ? ev.rootId : sessionId;
      rootActorId = id;
    }
    const entry = {
      id,
      sessionId,
      parentId: parent?.id ?? null,
      parentSessionId: parent?.sessionId ?? null,
      isRoot,
      src: typeof ev.src === "string" ? ev.src : null,
      snapshot: ev.snapshot,
    };
    actors.set(sessionId, entry);
    if (isRoot && !initPushed) {
      const ctx = {
        kind: "init",
        actorId: id,
        sessionId,
        isRoot: true,
        event: null,
        eventType: null,
        snapshot: ev.snapshot,
        actors,
        inspectionEvent: ev,
      };
      pendingInit = { ctx, ev };
    }
  }

  function handleTransitionEvent(ev) {
    const ref = refIdentity(ev.actorRef);
    const sessionId = ref?.sessionId ?? (typeof ev.rootId === "string" ? ev.rootId : rootSessionId ?? "root");
    const actorId = ref?.id ?? actors.get(sessionId)?.id ?? rootActorId ?? "root";
    const eventRootId = typeof ev.rootId === "string" ? ev.rootId : null;
    if (rootSessionId === null && eventRootId !== null) {
      rootSessionId = eventRootId;
    }
    const isRoot = isRootActor(sessionId, actorId, eventRootId);
    const prevEntry = actors.get(sessionId);
    const prevSnapshot = prevEntry?.snapshot;

    actors.set(sessionId, {
      id: actorId,
      sessionId,
      parentId: prevEntry?.parentId ?? null,
      parentSessionId: prevEntry?.parentSessionId ?? null,
      isRoot,
      src: prevEntry?.src ?? null,
      snapshot: ev.snapshot,
    });

    const eventType =
      typeof ev.eventType === "string" && ev.eventType.length > 0
        ? ev.eventType
        : typeof ev.event?.type === "string"
          ? ev.event.type
          : "";

    if (!isRoot && !includeChildActors) return;

    if (eventType === "xstate.init") {
      if (isRoot) {
        pendingInit = null;
        if (!initPushed) {
          initPushed = true;
          const ctx = {
            kind: "init",
            actorId,
            sessionId,
            isRoot: true,
            event: ev.event ?? null,
            eventType,
            snapshot: ev.snapshot,
            actors,
            inspectionEvent: ev,
          };
          const state = project(ctx);
          if (state != null) pushObservation({ state }, ev);
        }
      }
      return;
    }

    if (eventType === "xstate.stop") {
      const mapped =
        actionMap && Object.prototype.hasOwnProperty.call(actionMap, "xstate.stop");
      if (!mapped && !includeStopEvents) return;
    }

    if (ignoredSet.has(eventType)) return;
    if (ignoreUnhandled && isUnhandledTransition(ev, prevSnapshot)) return;

    flushPendingInit();

    const ctx = {
      kind: "transition",
      actorId,
      sessionId,
      isRoot,
      event: ev.event ?? null,
      eventType,
      snapshot: ev.snapshot,
      actors,
      inspectionEvent: ev,
    };
    const state = project(ctx);
    if (state == null) return;

    const action = resolveAction(ev.event ?? { type: eventType }, ctx, mapAction, actionMap);
    const obs = action ? { action, state } : { state };
    pushObservation(obs, ev);
  }

  function inspect(ev) {
    if (!ev || typeof ev !== "object") return;
    if (divergence !== null && !throwOnDiverge) return;
    if (ev.type === "@xstate.actor") {
      handleActorEvent(ev);
    } else if (ev.type === "@xstate.transition") {
      handleTransitionEvent(ev);
    }
  }

  function assertOk() {
    if (divergence !== null) throw divergence;
  }

  function finish() {
    flushPendingInit();
    return session.finish();
  }

  function assertFinished() {
    if (divergence !== null) throw divergence;
    const res = finish();
    if (res.status === "coverage_failed") {
      throw new XStateCoverageError(res);
    }
    if (res.status !== "ok") {
      throw new XStateDivergenceError(
        { ...res, step: res.diverged_line || stepCount },
        null,
        null,
      );
    }
    return res;
  }

  function reset() {
    actors.clear();
    steps.length = 0;
    stepCount = 0;
    rootSessionId = null;
    rootActorId = null;
    pendingInit = null;
    initPushed = false;
    divergence = null;
    session.reset();
  }

  function close() {
    session.close();
  }

  return {
    inspect,
    actors,
    steps,
    session,
    get divergence() {
      return divergence;
    },
    assertOk,
    finish,
    assertFinished,
    reset,
    close,
    [Symbol.dispose]() {
      close();
    },
  };
}

function serializeSnapshot(snap) {
  if (!snap || typeof snap !== "object") return snap ?? null;
  const out = {};
  if (snap.status !== undefined) out.status = snap.status;
  if (snap.value !== undefined) out.value = snap.value;
  if (snap.context !== undefined) out.context = snap.context;
  if (snap.output !== undefined) out.output = snap.output;
  if (snap.error !== undefined) {
    out.error = snap.error instanceof Error ? snap.error.message : snap.error;
  }
  return out;
}

/**
 * Converts a live XState v6 InspectionEvent into a cycle-free JSON-serializable record
 * compatible with both `validateXStateNdjson` and `ttla --trace --trace-format xstate`.
 */
export function serializeInspectionEvent(ev) {
  if (!ev || typeof ev !== "object") return null;
  if (ev.type === "@xstate.actor") {
    return {
      type: "@xstate.actor",
      rootId: typeof ev.rootId === "string" ? ev.rootId : "",
      id: typeof ev.id === "string" ? ev.id : "",
      actorRef: refIdentity(ev.actorRef),
      parentRef: refIdentity(ev.parentRef),
      src: typeof ev.src === "string" ? ev.src : null,
      snapshot: serializeSnapshot(ev.snapshot),
    };
  }
  if (ev.type === "@xstate.transition") {
    const eventType =
      typeof ev.eventType === "string"
        ? ev.eventType
        : typeof ev.event?.type === "string"
          ? ev.event.type
          : "";
    return {
      type: "@xstate.transition",
      rootId: typeof ev.rootId === "string" ? ev.rootId : "",
      actorRef: refIdentity(ev.actorRef),
      sourceRef: refIdentity(ev.sourceRef),
      targetRef: refIdentity(ev.targetRef),
      eventType,
      event: ev.event ?? { type: eventType },
      snapshot: serializeSnapshot(ev.snapshot),
      microstepsCount: Array.isArray(ev.microsteps) ? ev.microsteps.length : 0,
      actions: Array.isArray(ev.actions)
        ? ev.actions.map((a) => ({ type: String(a?.type ?? "") }))
        : [],
      sent: Array.isArray(ev.sent)
        ? ev.sent.map((s) => ({
            targetId: String(s?.targetId ?? ""),
            event: s?.event ?? null,
            ...(s?.delay !== undefined ? { delay: s.delay } : {}),
          }))
        : [],
      rejections: Array.isArray(ev.rejections) ? ev.rejections : [],
    };
  }
  return null;
}

/**
 * Records XState v6 `inspect` events as NDJSON lines for offline validation
 * (`ttla --trace --trace-format xstate`, `ttla conform --trace-format xstate`, or `validateXStateNdjson`).
 */
export function createXStateNdjsonRecorder(options = {}) {
  const { onLine = null } = options;
  const lines = [];
  const snapshots = new Map();
  let rootSessionId = null;

  function inspect(ev) {
    const rec = serializeInspectionEvent(ev);
    if (rec === null) return;
    // Object identity is lost at JSON serialization. Compare within each actor lease.
    const root = typeof ev.rootId === "string" ? ev.rootId : null;
    const actor = rec.type === "@xstate.actor";
    const fallback = actor ? ((!rec.parentRef && root) || rec.id || "root") : root ?? rootSessionId;
    const id = rec.actorRef?.sessionId ?? fallback ?? "root";
    if (actor && !rec.parentRef) rootSessionId ??= root ?? id;
    if (!actor) {
      rootSessionId ??= root;
      rec.unhandled = isUnhandledTransition(ev, snapshots.get(id));
    }
    snapshots.set(id, ev.snapshot);
    const line = JSON.stringify(rec);
    lines.push(line);
    if (typeof onLine === "function") onLine(line);
  }

  return {
    inspect,
    lines,
    toNdjson() {
      return lines.length > 0 ? `${lines.join("\n")}\n` : "";
    },
    clear() {
      lines.length = 0;
      snapshots.clear();
      rootSessionId = null;
    },
  };
}

/**
 * Validates a recorded XState v6 inspection NDJSON string against a prepared `@tiger-tla/core` Model.
 */
export function validateXStateNdjson(model, ndjson, options = {}) {
  const oracle = createXStateOracle(model, { ...options, throwOnDiverge: false });
  try {
    for (const rawLine of ndjson.split("\n")) {
      const trimmed = rawLine.trim();
      if (!trimmed) continue;
      oracle.inspect(JSON.parse(trimmed));
      if (oracle.divergence !== null) {
        return oracle.divergence.stepResult;
      }
    }
    return oracle.finish();
  } finally {
    oracle.close();
  }
}
