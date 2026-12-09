/**
 * Interactive SVG state-space explorer for a WASM `CsrGraph` (client only;
 * module scope is DOM-free). States are laid out in BFS levels top-to-bottom;
 * the current walk is drawn in vermilion, edges whose action matches the
 * hovered action light up (prefix match: `Grant` lights `Grant("c1")`,
 * `Grant("c2")`, ...), and clicking a state (or Enter/Space on a focused
 * state) jumps the studio there. The SVG is drawn 1:1 in CSS pixels, so a big
 * graph scrolls inside its container instead of shrinking its hit targets.
 *
 * Self-contained on purpose (no /visualizer.js or /bus.js): the studio owns
 * selection state and pushes it in through `update`, so nothing global is
 * shared with the Playground's visualizer.
 */
import type { WasmCheckResult } from "../../../contracts.ts";
import { svg } from "./motion.ts";
import { actionMatches } from "./spec.ts";
import type { WalkStep } from "./trace.ts";

export interface StateGraphOptions {
  readonly result: WasmCheckResult | null;
  readonly walk: ReadonlyArray<WalkStep>;
  readonly cursor: number;
  readonly highlightedAction: string | null;
  /** Graph state that violates the checked rule (last counterexample state), if any. */
  readonly violatedState: number | null;
  readonly onSelectState: (state: number) => void;
  readonly onHoverAction: (action: string | null) => void;
}

export interface StateGraphHandle {
  readonly update: (next: Partial<StateGraphOptions>) => void;
  /** How many states are drawn vs. how many exist. */
  readonly coverage: () => { readonly shown: number; readonly total: number };
  readonly destroy: () => void;
}

const MAX_NODES = 160;
const LEVEL_GAP = 64;
const NODE_GAP = 46;
const NODE_R = 11;
/** Invisible hit circle: 44px target (NODE_GAP keeps neighbours from overlapping). */
const HIT_R = 22;
const PAD = 26;

let instanceCounter = 0;

interface Layout {
  readonly positions: ReadonlyMap<number, { readonly x: number; readonly y: number }>;
  readonly width: number;
  readonly height: number;
}

const layoutGraph = (result: WasmCheckResult, keep: ReadonlySet<number>): Layout => {
  const graph = result.graph;
  const positions = new Map<number, { x: number; y: number }>();
  if (graph === undefined) return { positions, width: 0, height: 0 };
  const chosen: Array<number> = [...keep].filter((id) => id >= 0 && id < graph.state_count);
  for (let id = 0; id < graph.state_count && chosen.length < MAX_NODES; id += 1) {
    if (!keep.has(id)) chosen.push(id);
  }
  const byLevel = new Map<number, Array<number>>();
  for (const id of chosen) {
    const level = graph.level[id] ?? 1;
    const bucket = byLevel.get(level) ?? [];
    bucket.push(id);
    byLevel.set(level, bucket);
  }
  const levels = [...byLevel.keys()].sort((a, b) => a - b);
  const widest = Math.max(1, ...[...byLevel.values()].map((bucket) => bucket.length));
  const width = Math.max(280, PAD * 2 + (widest - 1) * NODE_GAP);
  levels.forEach((level, row) => {
    const bucket = (byLevel.get(level) ?? []).sort((a, b) => a - b);
    const span = (bucket.length - 1) * NODE_GAP;
    bucket.forEach((id, column) => {
      positions.set(id, { x: width / 2 - span / 2 + column * NODE_GAP, y: PAD + row * LEVEL_GAP });
    });
  });
  return { positions, width, height: PAD * 2 + Math.max(0, levels.length - 1) * LEVEL_GAP };
};

const edgePath = (a: { x: number; y: number }, b: { x: number; y: number }, self: boolean): string => {
  if (self) {
    return `M ${a.x + NODE_R * 0.7} ${a.y - NODE_R * 0.7} C ${a.x + 30} ${a.y - 30}, ${a.x + 30} ${a.y + 30}, ${a.x + NODE_R * 0.7} ${a.y + NODE_R * 0.7}`;
  }
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const length = Math.max(1, Math.hypot(dx, dy));
  const ux = dx / length;
  const uy = dy / length;
  const start = { x: a.x + ux * NODE_R, y: a.y + uy * NODE_R };
  const end = { x: b.x - ux * (NODE_R + 3), y: b.y - uy * (NODE_R + 3) };
  if (dy > 0 && dy <= LEVEL_GAP + 1) return `M ${start.x} ${start.y} L ${end.x} ${end.y}`;
  // Back edges and long jumps bow out sideways so they do not cross nodes.
  const bow = (dy <= 0 ? 1 : 0.6) * Math.min(90, 26 + length * 0.3);
  const cx = (start.x + end.x) / 2 - uy * bow;
  const cy = (start.y + end.y) / 2 + ux * bow;
  return `M ${start.x} ${start.y} Q ${cx} ${cy} ${end.x} ${end.y}`;
};

export const mountStateGraph = (host: HTMLElement, options: StateGraphOptions): StateGraphHandle => {
  instanceCounter += 1;
  const markerId = `learn-graph-arrow-${instanceCounter}`;
  const markerHotId = `${markerId}-hot`;
  let current = options;
  let renderedResult: WasmCheckResult | null | undefined;
  let renderedKeep = "";
  let edgeEls: Array<{ readonly el: SVGGElement; readonly from: number; readonly to: number; readonly action: string }> = [];
  let nodeEls = new Map<number, SVGGElement>();
  let shown = 0;
  let destroyed = false;

  const root = svg("svg", {
    class: "learn-graph-svg",
    role: "group",
    "aria-label": "Reachable state graph. Choose a state to jump there.",
    preserveAspectRatio: "xMidYMin meet",
  });
  const empty = document.createElement("p");
  empty.className = "learn-graph-empty";
  host.replaceChildren(root, empty);

  const build = (): void => {
    const result = current.result;
    renderedResult = result;
    edgeEls = [];
    nodeEls = new Map();
    root.replaceChildren();
    const graph = result?.graph;
    if (result === null || graph === undefined || graph.state_count === 0) {
      shown = 0;
      root.setAttribute("viewBox", "0 0 10 10");
      root.style.display = "none";
      empty.hidden = false;
      empty.textContent =
        result === null
          ? "The state graph appears after the first check."
          : `No state graph: the checker returned ${result.status}${result.message === undefined ? "" : ` (${result.message})`}.`;
      return;
    }
    root.style.display = "";
    empty.hidden = true;
    const keep = new Set(current.walk.map((step) => step.state));
    renderedKeep = [...keep].sort((a, b) => a - b).join(",");
    for (const id of graph.init_indices) keep.add(id);
    const layout = layoutGraph(result, keep);
    shown = layout.positions.size;
    const height = Math.max(layout.height, 60);
    root.setAttribute("viewBox", `0 0 ${layout.width} ${height}`);
    root.setAttribute("width", String(layout.width));
    root.setAttribute("height", String(height));

    const arrow = (id: string, cls: string): SVGMarkerElement =>
      svg(
        "marker",
        { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse", class: cls },
        svg("path", { d: "M 0 0 L 10 5 L 0 10 z" }),
      );
    root.append(svg("defs", {}, arrow(markerId, "learn-graph-marker"), arrow(markerHotId, "learn-graph-marker is-hot")));

    const edgeLayer = svg("g", { class: "learn-graph-edges" });
    const nodeLayer = svg("g", { class: "learn-graph-nodes" });
    root.append(edgeLayer, nodeLayer);

    for (const [from, a] of layout.positions) {
      const start = graph.offsets[from] ?? 0;
      const stop = graph.offsets[from + 1] ?? start;
      for (let edge = start; edge < stop; edge += 1) {
        const to = graph.edges[edge];
        if (to === undefined) continue;
        const b = layout.positions.get(to);
        if (b === undefined) continue;
        const action = result.actions?.[graph.edge_acts[edge] ?? -1] ?? "?";
        const d = edgePath(a, b, from === to);
        const group = svg(
          "g",
          { class: "learn-graph-edge", "data-action": action },
          svg("title", {}, `${action}: state ${from + 1} → state ${to + 1}`),
          svg("path", { class: "learn-graph-edge-hit", d }),
          svg("path", { class: "learn-graph-edge-line", d, "marker-end": `url(#${markerId})` }),
        );
        edgeLayer.append(group);
        edgeEls.push({ el: group, from, to, action });
      }
    }

    for (const [id, p] of layout.positions) {
      const label = result.states_text?.[id] ?? "";
      const isInit = graph.init_indices.includes(id);
      const group = svg(
        "g",
        {
          class: "learn-graph-node",
          transform: `translate(${p.x} ${p.y})`,
          tabindex: 0,
          role: "button",
          "aria-label": `State ${id + 1}${isInit ? ", initial" : ""}, depth ${graph.level[id] ?? "?"}: ${label.replace(/^\s*\/\\\s*/, "").replace(/\s*\n\s*\/\\\s*/g, ", ")}`,
          "data-state": id,
          "data-init": isInit ? "true" : "false",
        },
        svg("title", {}, `State ${id + 1} (depth ${graph.level[id] ?? "?"})\n${label}`),
        svg("circle", { class: "learn-graph-node-hit", r: HIT_R }),
        svg("circle", { class: "learn-graph-node-ring", r: NODE_R + 4 }),
        svg("circle", { class: "learn-graph-node-dot", r: NODE_R }),
        svg("text", { class: "learn-graph-node-label", "text-anchor": "middle", "dominant-baseline": "central" }, String(id + 1)),
      );
      nodeLayer.append(group);
      nodeEls.set(id, group);
    }
  };

  const paint = (): void => {
    const walk = current.walk;
    const cursor = current.cursor;
    const pathEdges = new Set<string>();
    const onPath = new Set<number>();
    walk.forEach((step, index) => {
      onPath.add(step.state);
      const prev = walk[index - 1];
      if (prev !== undefined && index <= cursor) pathEdges.add(`${prev.state}>${step.state}`);
    });
    const hot = current.highlightedAction;
    for (const edge of edgeEls) {
      const isHot = hot !== null && hot !== "" && actionMatches(edge.action, hot);
      const isPath = pathEdges.has(`${edge.from}>${edge.to}`);
      edge.el.dataset.hot = isHot ? "true" : "false";
      edge.el.dataset.path = isPath ? "true" : "false";
      edge.el.lastElementChild?.setAttribute("marker-end", `url(#${isHot || isPath ? markerHotId : markerId})`);
    }
    const currentState = walk[cursor]?.state ?? -1;
    for (const [id, node] of nodeEls) {
      node.dataset.current = id === currentState ? "true" : "false";
      node.dataset.path = onPath.has(id) ? "true" : "false";
      node.dataset.violated = id === current.violatedState ? "true" : "false";
    }
  };

  const onClick = (event: MouseEvent): void => {
    const node = event.target instanceof Element ? event.target.closest<SVGGElement>(".learn-graph-node") : null;
    const state = node?.dataset.state;
    if (state !== undefined) current.onSelectState(Number(state));
  };
  const onKeyDown = (event: KeyboardEvent): void => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const node = event.target instanceof Element ? event.target.closest<SVGGElement>(".learn-graph-node") : null;
    const state = node?.dataset.state;
    if (state === undefined) return;
    event.preventDefault();
    current.onSelectState(Number(state));
    // The node is rebuilt only when the graph changes; keep focus on it for the next key press.
    nodeEls.get(Number(state))?.focus();
  };
  let hovered: string | null = null;
  const onPointerOver = (event: PointerEvent): void => {
    const edge = event.target instanceof Element ? event.target.closest<SVGGElement>(".learn-graph-edge") : null;
    const action = edge?.dataset.action ?? null;
    if (action === hovered) return;
    hovered = action;
    current.onHoverAction(action);
  };
  const onPointerLeave = (): void => {
    if (hovered === null) return;
    hovered = null;
    current.onHoverAction(null);
  };
  root.addEventListener("click", onClick);
  root.addEventListener("keydown", onKeyDown);
  root.addEventListener("pointerover", onPointerOver);
  root.addEventListener("pointerleave", onPointerLeave);

  build();
  paint();

  return {
    update: (next) => {
      if (destroyed) return;
      current = { ...current, ...next };
      const keep = [...new Set(current.walk.map((step) => step.state))].sort((a, b) => a - b).join(",");
      const graph = current.result?.graph;
      const walkOutside = graph !== undefined && graph.state_count > MAX_NODES && keep !== renderedKeep;
      if (current.result !== renderedResult || walkOutside) build();
      paint();
    },
    coverage: () => ({ shown, total: current.result?.graph?.state_count ?? 0 }),
    destroy: () => {
      if (destroyed) return;
      destroyed = true;
      root.removeEventListener("click", onClick);
      root.removeEventListener("keydown", onKeyDown);
      root.removeEventListener("pointerover", onPointerOver);
      root.removeEventListener("pointerleave", onPointerLeave);
      host.replaceChildren();
    },
  };
};
