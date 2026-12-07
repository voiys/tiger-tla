// DOM helpers of the visualizer (WP-B): element builders, icons, text measuring. No dependencies.

const SVG_NS = "http://www.w3.org/2000/svg";

function setAttrs(node, attrs) {
  if (!attrs) return node;
  for (const k of Object.keys(attrs)) {
    const v = attrs[k];
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.setAttribute("class", v);
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  return node;
}
function append(node, kids) {
  for (const kid of kids) {
    if (kid === null || kid === undefined || kid === false) continue;
    if (Array.isArray(kid)) append(node, kid);
    else node.appendChild(typeof kid === "string" ? document.createTextNode(kid) : kid);
  }
  return node;
}

/** HTML element. `attrs.text` sets textContent; null / undefined / false attributes are skipped. */
export function h(tag, attrs, ...kids) { return append(setAttrs(document.createElement(tag), attrs), kids); }
/** SVG element, same rules as h(). */
export function svg(tag, attrs, ...kids) { return append(setAttrs(document.createElementNS(SVG_NS, tag), attrs), kids); }

const nf = new Intl.NumberFormat("en-US");
export const fmt = (n) => nf.format(n);
export const plural = (n, one, many) => `${fmt(n)} ${n === 1 ? one : many}`;

const ICONS = {
  first: "M4 3.5v9M12.5 3.5 6.5 8l6 4.5z",
  prev: "M10.5 3.5 5.5 8l5 4.5",
  play: "M5 3.2 12.5 8 5 12.8z",
  pause: "M5 3.5h2.2v9H5zM8.8 3.5H11v9H8.8z",
  next: "M5.5 3.5 10.5 8l-5 4.5",
  last: "M12 3.5v9M3.5 3.5 9.5 8l-6 4.5z",
  plus: "M8 3.5v9M3.5 8h9",
  minus: "M3.5 8h9",
  close: "M4 4l8 8M12 4l-8 8",
  help: "M5.9 6.1a2.2 2.2 0 1 1 3.3 1.9c-.8.5-1.2.9-1.2 1.8M8 12.3v.2",
};
const STROKED = new Set(["prev", "next", "plus", "minus", "close", "help"]);

/** 16px icon in currentColor, drawn on a 16x16 grid. */
export function icon(name) {
  if (!ICONS[name]) throw new Error(`icon: unknown icon "${name}"`);
  const stroked = STROKED.has(name);
  return svg("svg", { class: "viz-icon", viewBox: "0 0 16 16", width: 16, height: 16, "aria-hidden": "true", focusable: "false" },
    svg("path", {
      d: ICONS[name], fill: stroked ? "none" : "currentColor", stroke: "currentColor",
      "stroke-width": stroked ? 1.5 : 1.2, "stroke-linecap": "round", "stroke-linejoin": "round",
    }));
}

// ---- text measuring (canvas, cached)

const widthCache = new Map();
let measureCtx = null, measureFont = "", monoFamily = null;

function mono() {
  if (monoFamily === null) {
    monoFamily = getComputedStyle(document.documentElement).getPropertyValue("--font-mono").trim() || "monospace";
  }
  return monoFamily;
}

/** Width in px of `text` set in an explicit CSS font shorthand. */
export function textWidth(text, font) {
  const key = font + "\u0001" + text;
  let w = widthCache.get(key);
  if (w !== undefined) return w;
  if (!measureCtx) measureCtx = document.createElement("canvas").getContext("2d");
  if (measureFont !== font) { measureCtx.font = font; measureFont = font; }
  w = measureCtx.measureText(text).width;
  if (widthCache.size > 60000) widthCache.clear();
  widthCache.set(key, w);
  return w;
}

/** Width in px of `text` in the mono face (the face of every label drawn on the graph). */
export function measureText(text, { size = 11, weight = 400 } = {}) {
  return textWidth(String(text), `${weight} ${size}px ${mono()}`);
}

/** Longest prefix of `str` plus an ellipsis that fits in `max` px. */
export function fitText(str, max, font) {
  if (textWidth(str, font) <= max) return str;
  let lo = 0, hi = str.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (textWidth(str.slice(0, mid) + "…", font) <= max) lo = mid; else hi = mid - 1;
  }
  return str.slice(0, lo).trimEnd() + "…";
}
