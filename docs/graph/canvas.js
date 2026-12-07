// Camera and gestures of the graph canvas (WP-B). Plan §4.12, NEON §3.1 and §3.8.
//
// One camera { x, y, k }: screen = world * k + (x, y). `world` scales with it, `labels` only translates
// (label text keeps its size on screen). Camera math (clamp, fit, ensureVisible) is graph/camera.js.

import { clampCamera, frameFit, ensureVisible as cameraEnsureVisible, ZOOM } from "./camera.js";

const DEADZONE = 4;          // px a pointer travels before a press becomes a pan
const GLIDE_MS = 180;
const SETTLE_MS = 90;
const WHEEL_ZOOM = 0.0022;
const FRAME_KEEP = 600;
/** Below this viewport width one finger scrolls the page and two fingers move the graph (moderator decision 5). */
export const TOUCH_PAGE_SCROLL_BELOW = 900;

const r3 = (n) => Math.round(n * 1000) / 1000;

export function createCanvas({ svg, world, labels, getLayout, getViewport, onCamera, reducedMotion }) {
  const perf = (window.__tigerPerf = window.__tigerPerf || {});
  if (!Array.isArray(perf.lastFrameMs)) perf.lastFrameMs = [];

  let cam = { x: 0, y: 0, k: 1 };
  let raf = 0, lastFrame = 0, dirty = false, moving = false, settleTimer = 0, glide = null, moved = false, dead = false;
  let rect = null, rectAt = -1e9, suppressClick = false;
  const pointers = new Map();
  let drag = null, pinch = null, touchPinch = null;

  const pageScrollTouch = () => window.innerWidth < TOUCH_PAGE_SCROLL_BELOW;
  const reduced = () => (typeof reducedMotion === "function" ? reducedMotion() : !!reducedMotion);

  function write() {
    world.setAttribute("transform", `translate(${r3(cam.x)} ${r3(cam.y)}) scale(${cam.k})`);
    labels.setAttribute("transform", `translate(${r3(cam.x)} ${r3(cam.y)})`);
  }

  function settle() {
    settleTimer = 0;
    if (dead) return;
    if (glide || pointers.size || touchPinch) { settleTimer = setTimeout(settle, SETTLE_MS); return; }
    moving = false; lastFrame = 0;
    svg.classList.remove("is-moving");
    onCamera(cam, "settle");
  }
  function touchMoving() {
    if (!moving) { moving = true; svg.classList.add("is-moving"); }
    clearTimeout(settleTimer);
    settleTimer = setTimeout(settle, SETTLE_MS);
  }
  function schedule() { if (!raf && !dead) raf = requestAnimationFrame(frame); }

  function frame(now) {
    raf = 0;
    if (dead) return;
    if (glide) {
      const t = Math.min(1, (now - glide.t0) / GLIDE_MS), e = 1 - (1 - t) ** 3;
      // Interpolate log(k) and the world point under the viewport centre, so a zooming glide does not swing.
      const vp = getViewport();
      const k = Math.exp(glide.lk0 + (glide.lk1 - glide.lk0) * e);
      const cx = glide.cx0 + (glide.cx1 - glide.cx0) * e, cy = glide.cy0 + (glide.cy1 - glide.cy0) * e;
      cam = t >= 1 ? glide.to : { x: vp.w / 2 - cx * k, y: vp.h / 2 - cy * k, k };
      if (t >= 1) glide = null;
      dirty = true;
    }
    if (dirty) {
      dirty = false;
      write();
      touchMoving();
      onCamera(cam, "move");
    }
    if (moving) {
      if (lastFrame) { perf.lastFrameMs.push(now - lastFrame); if (perf.lastFrameMs.length > FRAME_KEEP) perf.lastFrameMs.splice(0, perf.lastFrameMs.length - FRAME_KEEP); }
      lastFrame = now;
      schedule();
    }
  }

  /** User zoom stays in [ZOOM.MIN, ZOOM.MAX]; a fit below the minimum can be kept but not zoomed out further. */
  function clampK(k) { return Math.max(Math.min(ZOOM.MIN, cam.k), Math.min(ZOOM.MAX, k)); }

  function clamp(c) {
    const L = getLayout(), vp = getViewport();
    if (!L || !vp.w || !vp.h) return c;
    const out = clampCamera(c, L, vp);
    if (out.k === c.k) return out;
    // camera.js pulled k back into the user range. A fitted k below that range is legal (plan §4.10):
    // keep k and clamp the pan against the drawing's screen box here.
    const b = L.bounds, k = c.k;
    const x = Math.min(0.65 * vp.w - b.x0 * k, Math.max(0.35 * vp.w - b.x1 * k, c.x));
    const y = Math.min(0.65 * vp.h - b.y0 * k, Math.max(0.35 * vp.h - b.y1 * k, c.y));
    return { x, y, k };
  }

  function userSet(next) {
    glide = null;
    const c = clamp(next);
    if (c.x === cam.x && c.y === cam.y && c.k === cam.k) return false;
    cam = c; moved = true; dirty = true;
    schedule();
    return true;
  }

  function set(camera, { animate = false } = {}) {
    if (!Number.isFinite(camera.x) || !Number.isFinite(camera.y) || !(camera.k > 0)) {
      throw new Error(`canvas.set: bad camera ${JSON.stringify(camera)}`);
    }
    const to = { x: camera.x, y: camera.y, k: camera.k };
    if (animate && !reduced()) {
      const vp = getViewport();
      glide = {
        t0: performance.now(), to,
        lk0: Math.log(cam.k), lk1: Math.log(to.k),
        cx0: (vp.w / 2 - cam.x) / cam.k, cy0: (vp.h / 2 - cam.y) / cam.k,
        cx1: (vp.w / 2 - to.x) / to.k, cy1: (vp.h / 2 - to.y) / to.k,
      };
      touchMoving();
      schedule();
      return;
    }
    glide = null;
    cam = to;
    write();
    onCamera(cam, "move");
    touchMoving();
  }

  function panBy(dx, dy) { return userSet({ x: cam.x + dx, y: cam.y + dy, k: cam.k }); }
  function zoomAt(px, py, factor) {
    const k = clampK(cam.k * factor);
    return userSet({ x: px - (px - cam.x) * (k / cam.k), y: py - (py - cam.y) * (k / cam.k), k });
  }
  function zoomBy(factor) { const vp = getViewport(); return zoomAt(vp.w / 2, vp.h / 2, factor); }
  function fit() {
    const L = getLayout(), vp = getViewport();
    if (!L || !vp.w || !vp.h) return;
    moved = true;
    set(frameFit(L, vp), { animate: true });
  }
  function ensureVisible(keys, viewport) {
    const L = getLayout(), vp = viewport || getViewport();
    if (!L || !vp.w || !vp.h) return false;
    const from = glide ? glide.to : cam;
    const next = cameraEnsureVisible(from, L, vp, keys.filter((k) => L.nodeAt.has(k)));
    if (!next) return false;
    set(next, { animate: true });
    return true;
  }

  // ---- input

  function local(e) {
    const now = performance.now();
    if (!rect || now - rectAt > 250) { rect = svg.getBoundingClientRect(); rectAt = now; }
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }
  function spread() {
    const [a, b] = [...pointers.values()];
    return { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2 };
  }
  function pinchTo(prev, next) {
    const k = clampK(cam.k * (next.d / prev.d));
    // Zoom around the previous midpoint, then follow the midpoint's own movement.
    userSet({ x: next.mx - (prev.mx - cam.x) * (k / cam.k), y: next.my - (prev.my - cam.y) * (k / cam.k), k });
  }

  function onPointerDown(e) {
    suppressClick = false;
    if (e.pointerType === "touch" && pageScrollTouch()) return;   // touch events below handle two fingers
    if (e.pointerType === "mouse" && e.button !== 0) return;
    glide = null; rectAt = -1e9;
    const p = local(e);
    pointers.set(e.pointerId, p);
    if (pointers.size === 1) { drag = { id: e.pointerId, x0: p.x, y0: p.y, x: p.x, y: p.y, on: false }; pinch = null; }
    else if (pointers.size === 2) { drag = null; pinch = spread(); suppressClick = true; for (const id of pointers.keys()) svg.setPointerCapture(id); }
  }
  function onPointerMove(e) {
    if (!pointers.has(e.pointerId)) return;
    const p = local(e);
    pointers.set(e.pointerId, p);
    if (pinch && pointers.size === 2) { const next = spread(); pinchTo(pinch, next); pinch = next; return; }
    if (!drag || drag.id !== e.pointerId) return;
    if (!drag.on) {
      if (Math.hypot(p.x - drag.x0, p.y - drag.y0) < DEADZONE) return;
      drag.on = true; suppressClick = true;
      svg.setPointerCapture(e.pointerId);
      svg.classList.add("is-dragging");
    }
    panBy(p.x - drag.x, p.y - drag.y);
    drag.x = p.x; drag.y = p.y;
  }
  function onPointerUp(e) {
    if (!pointers.delete(e.pointerId)) return;
    if (svg.hasPointerCapture(e.pointerId)) svg.releasePointerCapture(e.pointerId);
    pinch = null;
    if (drag && drag.id === e.pointerId) drag = null;
    if (pointers.size === 1) { const [id, p] = [...pointers.entries()][0]; drag = { id, x0: p.x, y0: p.y, x: p.x, y: p.y, on: true }; }
    if (!pointers.size) svg.classList.remove("is-dragging");
  }
  /** A press that became a pan or a pinch must not also select the node under it. */
  function onClickCapture(e) {
    if (!suppressClick) return;
    suppressClick = false;
    e.stopImmediatePropagation();
    e.preventDefault();
  }

  function touchSpread(e) {
    const a = e.touches[0], b = e.touches[1];
    if (!rect || performance.now() - rectAt > 250) { rect = svg.getBoundingClientRect(); rectAt = performance.now(); }
    const ax = a.clientX - rect.left, ay = a.clientY - rect.top, bx = b.clientX - rect.left, by = b.clientY - rect.top;
    return { d: Math.hypot(ax - bx, ay - by) || 1, mx: (ax + bx) / 2, my: (ay + by) / 2 };
  }
  function onTouchStart(e) {
    if (!pageScrollTouch()) return;
    if (e.touches.length !== 2 || !e.cancelable) { touchPinch = null; return; }   // not cancelable: the page is already scrolling
    e.preventDefault();
    glide = null; rectAt = -1e9;
    touchPinch = touchSpread(e);
    suppressClick = true;
  }
  function onTouchMove(e) {
    if (!touchPinch || e.touches.length !== 2) return;
    if (e.cancelable) e.preventDefault();
    const next = touchSpread(e);
    pinchTo(touchPinch, next);
    touchPinch = next;
  }
  function onTouchEnd(e) { if (e.touches.length < 2) touchPinch = null; }

  function onWheel(e) {
    const L = getLayout();
    if (!L) return;
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? getViewport().h : 1;
    if (e.ctrlKey || e.metaKey) {
      e.preventDefault();
      const p = local(e);
      zoomAt(p.x, p.y, Math.exp(-e.deltaY * unit * WHEEL_ZOOM));
      return;
    }
    // At the clamp in the wheel's direction the event is left alone, so the page can scroll.
    if (panBy(-e.deltaX * unit, -e.deltaY * unit)) e.preventDefault();
  }
  function onDblClick(e) {
    if (e.target.closest && e.target.closest(".viz-node")) return;
    e.preventDefault();
    const p = local(e), factor = e.shiftKey ? 1 / 1.5 : 1.5;
    const k = clampK(cam.k * factor);
    const to = clamp({ x: p.x - (p.x - cam.x) * (k / cam.k), y: p.y - (p.y - cam.y) * (k / cam.k), k });
    moved = true;
    set(to, { animate: true });
  }

  svg.addEventListener("pointerdown", onPointerDown);
  svg.addEventListener("pointermove", onPointerMove);
  // On window: a press released outside the svg before it became a pan is not captured, and must still end.
  window.addEventListener("pointerup", onPointerUp);
  window.addEventListener("pointercancel", onPointerUp);
  svg.addEventListener("click", onClickCapture, true);
  svg.addEventListener("wheel", onWheel, { passive: false });
  svg.addEventListener("dblclick", onDblClick);
  svg.addEventListener("touchstart", onTouchStart, { passive: false });
  svg.addEventListener("touchmove", onTouchMove, { passive: false });
  svg.addEventListener("touchend", onTouchEnd);
  svg.addEventListener("touchcancel", onTouchEnd);
  write();

  return {
    camera: () => ({ x: cam.x, y: cam.y, k: cam.k }),
    /** The camera a running glide will end on, else the current one. */
    target: () => (glide ? { ...glide.to } : { x: cam.x, y: cam.y, k: cam.k }),
    set, panBy, zoomAt, zoomBy, fit, ensureVisible,
    userMoved: () => moved,
    resetUserMoved() { moved = false; },
    isMoving: () => moving,
    destroy() {
      dead = true;
      if (raf) cancelAnimationFrame(raf);
      clearTimeout(settleTimer);
      svg.removeEventListener("pointerdown", onPointerDown);
      svg.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
      svg.removeEventListener("click", onClickCapture, true);
      svg.removeEventListener("wheel", onWheel);
      svg.removeEventListener("dblclick", onDblClick);
      svg.removeEventListener("touchstart", onTouchStart);
      svg.removeEventListener("touchmove", onTouchMove);
      svg.removeEventListener("touchend", onTouchEnd);
      svg.removeEventListener("touchcancel", onTouchEnd);
      svg.classList.remove("is-moving", "is-dragging");
    },
  };
}
