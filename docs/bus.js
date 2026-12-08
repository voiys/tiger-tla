// Shared selection bus (moderator-owned; see ../CONTRACT.md §3). Zero dependencies.
// One source of truth for what the user is looking at. Every view reads from it and writes to it;
// no view talks to another view directly.
//
//   const bus = createBus();
//   bus.subscribe((state, changed, source) => { ... });   // returns unsubscribe
//   bus.setModel(model, "shell");          // a GraphModel (CONTRACT §4) or null
//   bus.setActiveStep(3, "timeline");      // trace step index, clamped; also selects that step's state
//   bus.selectState(12, "graph");          // graph state id or null; also syncs activeStep if on the trace
//   bus.highlightAction("Enter(\"b\")", "trace");   // action label or null
//   bus.onHighlightAction((name, source) => { ... });
//   bus.setPlaying(true, "shell");         // trace autoplay

/** @typedef {{ model: any, activeStep: number, selectedStateId: number|null,
 *              highlightedAction: string|null, playing: boolean, exploring: boolean }} BusState */

export function createBus() {
  /** @type {BusState} */
  const state = {
    model: null,
    activeStep: 0,
    selectedStateId: null,
    highlightedAction: null,
    playing: false,
    playSpeed: 1,
    exploring: false, // true while the user walks a passing model from Init (no trace)
  };
  const subs = new Set();
  const actionSubs = new Set();

  function emit(changed, source) {
    if (changed.length === 0) return;
    const snapshot = Object.freeze({ ...state });
    for (const fn of subs) fn(snapshot, changed, source);
    if (changed.includes("highlightedAction")) {
      for (const fn of actionSubs) fn(state.highlightedAction, source);
    }
  }

  function apply(patch, source) {
    const changed = [];
    for (const k of Object.keys(patch)) {
      if (!(k in state)) throw new Error(`bus: unknown key ${k}`);
      if (state[k] !== patch[k]) { state[k] = patch[k]; changed.push(k); }
    }
    emit(changed, source);
  }

  function steps() {
    return state.model && state.model.trace ? state.model.trace.steps : [];
  }

  function canPlay() {
    return steps().length > 1 || !!(state.model && state.model.graph && state.model.graph.state_count > 1);
  }

  return {
    get: () => Object.freeze({ ...state }),
    subscribe(fn) { subs.add(fn); return () => subs.delete(fn); },
    onHighlightAction(fn) { actionSubs.add(fn); return () => actionSubs.delete(fn); },

    setModel(model, source = "unknown") {
      const first = model && model.trace && model.trace.steps.length ? model.trace.steps[0].state : null;
      const init = model && model.graph && model.graph.init_indices.length ? model.graph.init_indices[0] : null;
      apply({
        model,
        activeStep: 0,
        selectedStateId: first ?? init ?? null,
        highlightedAction: null,
        playing: false,
        exploring: false,
      }, source);
    },

    setActiveStep(i, source = "unknown") {
      const s = steps();
      if (s.length === 0) return;
      const idx = Math.max(0, Math.min(s.length - 1, i | 0));
      const st = s[idx].state;
      apply({
        activeStep: idx,
        selectedStateId: st ?? state.selectedStateId,
        highlightedAction: s[idx].action ?? null,
        playing: idx === s.length - 1 ? false : state.playing,
      }, source);
    },

    selectState(id, source = "unknown") {
      const s = steps();
      const onTrace = id === null ? -1 : s.findIndex((x) => x.state === id);
      apply(onTrace >= 0
        ? { selectedStateId: id, activeStep: onTrace, highlightedAction: s[onTrace].action ?? null }
        : { selectedStateId: id }, source);
    },

    highlightAction(name, source = "unknown") { apply({ highlightedAction: name ?? null }, source); },
    setPlaying(on, source = "unknown") { apply({ playing: !!on && canPlay() }, source); },
    setPlaySpeed(speed, source = "unknown") {
      const valid = speed === 0.5 || speed === 1 || speed === 2 ? speed : 1;
      apply({ playSpeed: valid }, source);
    },
    setExploring(on, source = "unknown") { apply({ exploring: !!on }, source); },
  };
}
