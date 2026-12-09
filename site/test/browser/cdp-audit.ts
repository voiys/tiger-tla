#!/usr/bin/env bun
/**
 * V-19 / V-20 (DS G-10): headless Chromium audit over raw CDP (no Playwright
 * dependency) against a LIVE `alchemy dev`.
 *
 *   V01_BASE_URL=http://localhost:1337 bun run test/browser/cdp-audit.ts
 *
 * Needs `$V01_ARTIFACTS/share-ids.json` from test/live-edge.test.ts (the
 * created /p/:id). Writes `$V01_ARTIFACTS/cdp-audit.json` + screenshots and
 * exits 1 on any failed check. The browser process is always killed, even on
 * failure or SIGINT.
 *
 * Per route x viewport (9 x 3 = 27 runs):
 *   - 0 console.error / console.assert, 0 Log error entries, 0 pageerror
 *   - documentElement.scrollWidth <= innerWidth
 *   - at 768/390: every button / role control / form control / nav link that is
 *     visible is >= 44px in both dimensions
 *   - routes with a BilingualSpec: switching TLA+ <-> Plain English changes
 *     neither the .bspec height nor the document height (delta < 1px)
 *   - theme toggle sets data-theme="dark" (and back)
 */
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { spawn, type Subprocess } from "bun";

const BASE = process.env.V01_BASE_URL ?? "http://localhost:1337";
const ARTIFACTS = process.env.V01_ARTIFACTS ?? "/tmp/screenshots/v01";
mkdirSync(ARTIFACTS, { recursive: true });

const shareIds = JSON.parse(readFileSync(join(ARTIFACTS, "share-ids.json"), "utf8")) as { share: { id: string } };
const ROUTES = ["/", "/learn", "/learn/01-states", "/learn/02-nondeterminism", "/learn/07-protocols", "/docs", "/docs/reference/cli", "/playground", `/p/${shareIds.share.id}`];
const VIEWPORTS = [
  { name: "1440", width: 1440, height: 900, mobile: false },
  { name: "768", width: 768, height: 1024, mobile: true },
  { name: "390", width: 390, height: 844, mobile: true },
] as const;
const MORPH_ROUTES = new Set(["/", "/learn/01-states", "/learn/02-nondeterminism"]);

const findChrome = (): string => {
  const candidates = [
    process.env.V01_CHROME,
    join(homedir(), "Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell"),
    join(homedir(), "Library/Caches/ms-playwright/chromium_headless_shell-1254/chrome-headless-shell-mac-arm64/chrome-headless-shell"),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  ].filter((c): c is string => typeof c === "string" && c !== "");
  const found = candidates.find((c) => existsSync(c));
  if (found === undefined) throw new Error(`no Chromium found; tried ${candidates.join(", ")}`);
  return found;
};

// ---------------------------------------------------------------- CDP client
type Json = Record<string, unknown>;
interface CdpEvent {
  readonly method: string;
  readonly params: Json;
  readonly sessionId?: string;
}

class Cdp {
  private nextId = 1;
  private readonly pending = new Map<number, { resolve: (v: Json) => void; reject: (e: Error) => void; method: string }>();
  private readonly listeners = new Set<(e: CdpEvent) => void>();

  private constructor(private readonly ws: WebSocket) {
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(String(ev.data)) as { id?: number; result?: Json; error?: { message: string }; method?: string; params?: Json; sessionId?: string };
      if (typeof msg.id === "number") {
        const p = this.pending.get(msg.id);
        if (p === undefined) return;
        this.pending.delete(msg.id);
        if (msg.error !== undefined) p.reject(new Error(`${p.method}: ${msg.error.message}`));
        else p.resolve(msg.result ?? {});
      } else if (typeof msg.method === "string") {
        const event: CdpEvent = { method: msg.method, params: msg.params ?? {}, ...(msg.sessionId !== undefined ? { sessionId: msg.sessionId } : {}) };
        for (const l of this.listeners) l(event);
      }
    });
    ws.addEventListener("close", () => {
      for (const p of this.pending.values()) p.reject(new Error(`CDP socket closed during ${p.method}`));
      this.pending.clear();
    });
  }

  static async connect(wsUrl: string): Promise<Cdp> {
    const ws = new WebSocket(wsUrl);
    await new Promise<void>((resolve, reject) => {
      ws.addEventListener("open", () => resolve(), { once: true });
      ws.addEventListener("error", () => reject(new Error(`cannot connect to ${wsUrl}`)), { once: true });
    });
    return new Cdp(ws);
  }

  send(method: string, params: Json = {}, sessionId?: string): Promise<Json> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      this.ws.send(JSON.stringify({ id, method, params, ...(sessionId !== undefined ? { sessionId } : {}) }));
    });
  }

  on(listener: (e: CdpEvent) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  close(): void {
    this.ws.close();
  }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------- page helpers
class Page {
  readonly consoleErrors: Array<string> = [];
  readonly logErrors: Array<string> = [];
  readonly pageErrors: Array<string> = [];
  readonly httpErrors: Array<string> = [];
  private inflight = new Set<string>();
  private lastNetworkChange = Date.now();
  private loaded = false;
  private readonly off: () => void;

  constructor(
    private readonly cdp: Cdp,
    readonly sessionId: string,
  ) {
    this.off = cdp.on((e) => {
      if (e.sessionId !== sessionId) return;
      const p = e.params;
      switch (e.method) {
        case "Runtime.consoleAPICalled": {
          if (p.type === "error" || p.type === "assert") {
            const args = (p.args as Array<{ value?: unknown; description?: string }>).map((a) => a.description ?? JSON.stringify(a.value)).join(" ");
            this.consoleErrors.push(args);
          }
          break;
        }
        case "Runtime.exceptionThrown": {
          const d = p.exceptionDetails as { text: string; exception?: { description?: string } };
          this.pageErrors.push(d.exception?.description ?? d.text);
          break;
        }
        case "Log.entryAdded": {
          const entry = p.entry as { level: string; text: string; url?: string };
          if (entry.level === "error") this.logErrors.push(`${entry.text}${entry.url ? ` (${entry.url})` : ""}`);
          break;
        }
        case "Network.requestWillBeSent":
          this.inflight.add(String(p.requestId));
          this.lastNetworkChange = Date.now();
          break;
        case "Network.responseReceived": {
          const r = p.response as { status: number; url: string };
          if (r.status >= 400) this.httpErrors.push(`${r.status} ${r.url}`);
          break;
        }
        case "Network.loadingFinished":
        case "Network.loadingFailed":
          if (e.method === "Network.loadingFailed" && p.canceled !== true) this.httpErrors.push(`failed ${String(p.errorText)} (${String(p.type)})`);
          this.inflight.delete(String(p.requestId));
          this.lastNetworkChange = Date.now();
          break;
        case "Page.loadEventFired":
          this.loaded = true;
          break;
      }
    });
  }

  send(method: string, params: Json = {}): Promise<Json> {
    return this.cdp.send(method, params, this.sessionId);
  }

  async eval<T>(expression: string): Promise<T> {
    const r = await this.send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails !== undefined) throw new Error(`eval failed: ${JSON.stringify(r.exceptionDetails)}`);
    return (r.result as { value: T }).value;
  }

  async goto(url: string): Promise<void> {
    this.loaded = false;
    await this.send("Page.navigate", { url });
    const deadline = Date.now() + 20_000;
    while (!this.loaded) {
      if (Date.now() > deadline) throw new Error(`load timeout for ${url}`);
      await sleep(50);
    }
    await this.networkIdle();
  }

  async networkIdle(quietMs = 600, maxMs = 15_000): Promise<void> {
    const deadline = Date.now() + maxMs;
    while (Date.now() < deadline) {
      if (this.inflight.size === 0 && Date.now() - this.lastNetworkChange >= quietMs) return;
      await sleep(50);
    }
  }

  async screenshot(file: string, fullPage: boolean): Promise<void> {
    const params: Json = { format: "png", captureBeyondViewport: fullPage };
    if (fullPage) {
      await this.eval<unknown>("window.scrollTo(0, 0)");
      await sleep(300);
      const size = await this.eval<{ w: number; h: number }>("({ w: document.documentElement.scrollWidth, h: document.documentElement.scrollHeight })");
      params.clip = { x: 0, y: 0, width: size.w, height: size.h, scale: 1 };
    }
    const r = await this.send("Page.captureScreenshot", params);
    writeFileSync(file, Buffer.from(String(r.data), "base64"));
  }

  dispose(): void {
    this.off();
  }
}

// ---------------------------------------------------------------- in-page probes
const OVERFLOW_PROBE = `(() => {
  const iw = window.innerWidth;
  const sw = document.documentElement.scrollWidth;
  const offenders = [];
  if (sw > iw) {
    for (const el of document.querySelectorAll("body *")) {
      const r = el.getBoundingClientRect();
      if (r.right > iw + 0.5 && r.width > 0) offenders.push((el.id ? "#" + el.id : el.tagName.toLowerCase()) + "." + String(el.className).slice(0, 40) + " right=" + Math.round(r.right));
      if (offenders.length > 8) break;
    }
  }
  return { iw, sw, bodySw: document.body.scrollWidth, offenders };
})()`;

const TAP_PROBE = `(() => {
  const sel = 'button, [role="button"], [role="tab"], [role="switch"], [role="menuitem"], input:not([type="hidden"]), select, textarea, summary, nav a, header a, .btn, a.btn, a[class*="button"], a[class*="cta"]';
  const small = [];
  const denseRows = [];
  let checked = 0;
  const cls = (el) => String(el.className && el.className.baseVal !== undefined ? el.className.baseVal : el.className).split(" ")[0];
  const where = (el) => {
    const parts = [];
    for (let n = el.parentElement; n && parts.length < 3; n = n.parentElement) if (n.className) parts.push(n.tagName.toLowerCase() + "." + cls(n));
    return parts.join(" < ");
  };
  for (const el of document.querySelectorAll(sel)) {
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || cs.pointerEvents === "none") continue;
    let r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) continue;
    if (el.closest('[hidden], [aria-hidden="true"], [inert]')) continue;
    // off-canvas (closed drawers etc.) are not tappable
    if (r.right <= 0 || r.left >= window.innerWidth) continue;
    // a form control's hit area includes its <label>
    if (el.matches("input, select, textarea")) {
      const label = el.closest("label") || (el.id ? document.querySelector('label[for="' + CSS.escape(el.id) + '"]') : null);
      if (label) {
        const lr = label.getBoundingClientRect();
        r = { width: Math.max(r.width, lr.width), height: Math.max(r.height, lr.height) };
      }
    }
    checked++;
    if (r.width < 43.5 || r.height < 43.5) {
      const label = (el.getAttribute("aria-label") || el.textContent || el.getAttribute("placeholder") || el.tagName).trim().replace(/\\s+/g, " ").slice(0, 40);
      const desc = el.tagName.toLowerCase() + "." + cls(el) + " '" + label + "' " + Math.round(r.width) + "x" + Math.round(r.height) + " in " + where(el);
      // line rows of the line-locked spec listing: secondary, list-dense targets
      if (el.classList.contains("bspec-row")) denseRows.push(desc); else small.push(desc);
    }
  }
  return { checked, small, denseRows: denseRows.length, denseRowSample: denseRows.slice(0, 2) };
})()`;

const MORPH_PROBE = `(async () => {
  const spec = document.querySelector(".bspec");
  if (!spec) return { error: "no .bspec on page" };
  const tabs = [...spec.querySelectorAll(".bspec-tab")];
  if (tabs.length !== 2) return { error: "expected 2 .bspec-tab, got " + tabs.length };
  spec.scrollIntoView({ block: "center" });
  await new Promise(r => setTimeout(r, 300));
  const measure = () => ({ spec: spec.getBoundingClientRect().height, doc: document.documentElement.scrollHeight });
  const before = measure();
  const initial = tabs.find(t => t.getAttribute("aria-selected") === "true");
  const other = tabs.find(t => t.getAttribute("aria-selected") !== "true");
  if (!other) return { error: "no unselected tab" };
  const rows = [];
  // sample during the morph too, not just at rest
  other.click();
  for (let i = 0; i < 12; i++) { await new Promise(r => setTimeout(r, 60)); rows.push(measure()); }
  const after = measure();
  const switched = other.getAttribute("aria-selected") === "true";
  initial && initial.click();
  for (let i = 0; i < 12; i++) { await new Promise(r => setTimeout(r, 60)); rows.push(measure()); }
  const back = measure();
  const maxSpecDelta = Math.max(...rows.map(m => Math.abs(m.spec - before.spec)), Math.abs(after.spec - before.spec), Math.abs(back.spec - before.spec));
  const maxDocDelta = Math.max(...rows.map(m => Math.abs(m.doc - before.doc)), Math.abs(after.doc - before.doc), Math.abs(back.doc - before.doc));
  return { before, after, back, switched, from: initial && initial.textContent, to: other.textContent, maxSpecDelta, maxDocDelta };
})()`;

const THEME_PROBE = `(async () => {
  const btn = document.querySelector(".theme-toggle");
  if (!btn) return { error: "no .theme-toggle" };
  const r = btn.getBoundingClientRect();
  if (r.width === 0) return { error: "theme toggle not visible", hiddenAtThisWidth: true };
  const start = document.documentElement.dataset.theme;
  btn.click();
  await new Promise(r => setTimeout(r, 250));
  const afterOne = document.documentElement.dataset.theme;
  const btn2 = document.querySelector(".theme-toggle");
  btn2 && btn2.click();
  await new Promise(r => setTimeout(r, 250));
  const afterTwo = document.documentElement.dataset.theme;
  return { start, afterOne, afterTwo };
})()`;

const NONDET_PROBE = `(() => {
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const hits = [];
  while (walker.nextNode()) {
    const n = walker.currentNode;
    const idx = n.textContent.indexOf("Nondeterminism");
    if (idx === -1) continue;
    const range = document.createRange();
    range.setStart(n, idx);
    range.setEnd(n, idx + "Nondeterminism".length);
    const rects = [...range.getClientRects()].filter(r => r.width > 0);
    const host = n.parentElement;
    const inDag = !!(host && host.closest('svg, [class*="dag"], [class*="concept"]'));
    hits.push({ inDag, lines: rects.length, tag: host ? host.tagName.toLowerCase() + "." + String(host.className.baseVal ?? host.className).slice(0, 40) : "?" });
  }
  return hits;
})()`;

const CH07_PROBE = `(() => {
  const text = document.body.innerText;
  const rmLabels = ["RM 1", "RM 2", "RM 3", "rm1", "rm2", "rm3", "r1", "r2", "r3"];
  return {
    coordinator: /coordinator/i.test(text),
    rmHits: rmLabels.filter(l => text.includes(l)),
    hasTwoPhase: /two-phase commit/i.test(text),
  };
})()`;

/** Chapter state graph: after the auto-check, the graph must actually paint nodes. */
const GRAPH_PROBE = `(async () => {
  const host = document.querySelector(".learn-graph");
  if (!host) return { error: "no .learn-graph" };
  host.scrollIntoView({ block: "center" });
  await new Promise(r => setTimeout(r, 1200));
  const svgEl = host.querySelector("svg.learn-graph-svg");
  const empty = host.querySelector(".learn-graph-empty");
  const hostRect = host.getBoundingClientRect();
  const svgRect = svgEl ? svgEl.getBoundingClientRect() : null;
  const nodes = [...host.querySelectorAll(".learn-graph-node")];
  const visibleNodes = nodes.filter(n => { const r = n.getBoundingClientRect(); return r.width > 0 && r.height > 0; }).length;
  const caption = document.querySelector(".learn-graph-caption");
  const countLabel = [...document.querySelectorAll(".learn-bench-graph *")].map(e => e.textContent || "").find(t => /\\d+ states/.test(t)) || null;
  return {
    host: { w: Math.round(hostRect.width), h: Math.round(hostRect.height) },
    svg: svgRect ? { w: Math.round(svgRect.width), h: Math.round(svgRect.height), display: getComputedStyle(svgEl).display, viewBox: svgEl.getAttribute("viewBox"), wAttr: svgEl.getAttribute("width"), hAttr: svgEl.getAttribute("height") } : null,
    nodes: nodes.length,
    visibleNodes,
    edges: host.querySelectorAll(".learn-graph-edge").length,
    empty: empty && !empty.hidden ? empty.textContent : null,
    caption: caption ? caption.textContent : null,
    countLabel: countLabel ? countLabel.trim().slice(0, 60) : null,
  };
})()`;

// ---------------------------------------------------------------- run
interface RunResult {
  route: string;
  viewport: string;
  consoleErrors: Array<string>;
  logErrors: Array<string>;
  pageErrors: Array<string>;
  httpErrors: Array<string>;
  overflow: { iw: number; sw: number; bodySw: number; offenders: Array<string> };
  tap?: { checked: number; small: Array<string>; denseRows: number; denseRowSample: Array<string> };
  morph?: unknown;
  theme?: unknown;
  graph?: unknown;
  failures: Array<string>;
}

let chrome: Subprocess | null = null;
let profileDir: string | null = null;
const killChrome = () => {
  if (chrome !== null && chrome.exitCode === null) chrome.kill("SIGKILL");
  if (profileDir !== null) rmSync(profileDir, { recursive: true, force: true });
};
process.on("SIGINT", () => {
  killChrome();
  process.exit(130);
});
process.on("SIGTERM", () => {
  killChrome();
  process.exit(143);
});

const main = async (): Promise<number> => {
  const bin = findChrome();
  profileDir = mkdtempSync(join(tmpdir(), "v01-cdp-"));
  chrome = spawn([bin, "--headless", "--remote-debugging-port=0", `--user-data-dir=${profileDir}`, "--no-first-run", "--no-default-browser-check", "--hide-scrollbars", "--disable-gpu", "about:blank"], {
    stdout: "ignore",
    stderr: "pipe",
  });
  writeFileSync(join(ARTIFACTS, "chrome.pid"), String(chrome.pid));

  // DevTools prints "DevTools listening on ws://..." on stderr.
  const stderrStream = chrome.stderr;
  if (!(stderrStream instanceof ReadableStream)) throw new Error("chrome stderr is not a pipe");
  const reader = stderrStream.getReader();
  let stderr = "";
  let wsUrl: string | null = null;
  const deadline = Date.now() + 15_000;
  while (wsUrl === null) {
    if (Date.now() > deadline) throw new Error(`chrome did not report a DevTools URL:\n${stderr}`);
    const { value, done } = await reader.read();
    if (done) throw new Error(`chrome exited early:\n${stderr}`);
    stderr += new TextDecoder().decode(value);
    wsUrl = /DevTools listening on (ws:\/\/\S+)/.exec(stderr)?.[1] ?? null;
  }
  reader.releaseLock();
  const cdp = await Cdp.connect(wsUrl);
  const version = await cdp.send("Browser.getVersion");

  const results: Array<RunResult> = [];
  const extras: Json = { browser: version.product, chromeBin: bin };

  for (const vp of VIEWPORTS) {
    for (const route of ROUTES) {
      const { targetId } = (await cdp.send("Target.createTarget", { url: "about:blank" })) as { targetId: string };
      const { sessionId } = (await cdp.send("Target.attachToTarget", { targetId, flatten: true })) as { sessionId: string };
      const page = new Page(cdp, sessionId);
      try {
        await Promise.all([page.send("Page.enable"), page.send("Runtime.enable"), page.send("Log.enable"), page.send("Network.enable")]);
        await page.send("Emulation.setDeviceMetricsOverride", { width: vp.width, height: vp.height, deviceScaleFactor: 1, mobile: vp.mobile });
        if (vp.mobile) await page.send("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 5 });
        await page.goto(new URL(route, BASE).href);
        await sleep(400);

        const failures: Array<string> = [];
        const overflow = await page.eval<RunResult["overflow"]>(OVERFLOW_PROBE);
        if (overflow.sw > overflow.iw) failures.push(`horizontal overflow scrollWidth=${overflow.sw} > innerWidth=${overflow.iw}`);

        const r: RunResult = { route, viewport: vp.name, consoleErrors: [], logErrors: [], pageErrors: [], httpErrors: [], overflow, failures };
        if (vp.name !== "1440") {
          r.tap = await page.eval<NonNullable<RunResult["tap"]>>(TAP_PROBE);
          if (r.tap.small.length > 0) failures.push(`${r.tap.small.length} tap targets < 44px`);
        }
        if (MORPH_ROUTES.has(route)) {
          r.morph = await page.eval<Json>(MORPH_PROBE);
          const m = r.morph as { error?: string; switched?: boolean; maxSpecDelta?: number; maxDocDelta?: number };
          if (m.error !== undefined) failures.push(`morph: ${m.error}`);
          else {
            if (m.switched !== true) failures.push("morph: tab did not switch");
            if ((m.maxSpecDelta ?? Infinity) >= 1) failures.push(`morph: .bspec height delta ${m.maxSpecDelta}px`);
            if ((m.maxDocDelta ?? Infinity) >= 1) failures.push(`morph: document height delta ${m.maxDocDelta}px`);
          }
        }
        if (route === "/" || route === "/learn/01-states" || route === "/docs/reference/cli") {
          r.theme = await page.eval<Json>(THEME_PROBE);
          const t = r.theme as { error?: string; start?: string; afterOne?: string; afterTwo?: string; hiddenAtThisWidth?: boolean };
          if (t.error !== undefined && t.hiddenAtThisWidth !== true) failures.push(`theme: ${t.error}`);
          if (t.error === undefined && !(t.afterOne !== t.start && (t.afterOne === "dark" || t.afterOne === "light") && t.afterTwo === t.start)) failures.push(`theme: ${JSON.stringify(t)}`);
        }
        if (vp.name === "1440" && route === "/learn") {
          extras.nondeterminism = await page.eval<unknown>(NONDET_PROBE);
          const hits = extras.nondeterminism as Array<{ inDag: boolean; lines: number }>;
          const dag = hits.filter((h) => h.inDag);
          if (dag.length === 0) failures.push("DAG: no 'Nondeterminism' label found in the concept DAG");
          if (dag.some((h) => h.lines !== 1)) failures.push(`DAG: 'Nondeterminism' wraps: ${JSON.stringify(dag)}`);
          await page.screenshot(join(ARTIFACTS, "learn-index-final-1440.png"), true);
        }
        if (/^\/learn\/\d\d-/.test(route)) {
          r.graph = await page.eval<Json>(GRAPH_PROBE);
          const g = r.graph as { error?: string; visibleNodes?: number; svg?: { h: number } | null; empty?: string | null };
          if (g.error !== undefined) failures.push(`graph: ${g.error}`);
          else if ((g.visibleNodes ?? 0) === 0 || (g.svg?.h ?? 0) < 20) failures.push(`graph: nothing painted (${JSON.stringify(g)})`);
          await page.screenshot(join(ARTIFACTS, `graph-${vp.name}${route.replace(/\//g, "-")}.png`), false);
        }
        if (vp.name === "1440" && route === "/learn/07-protocols") {
          extras.ch07 = await page.eval<unknown>(CH07_PROBE);
          const c = extras.ch07 as { coordinator: boolean; rmHits: Array<string>; hasTwoPhase: boolean };
          if (!c.coordinator || !c.hasTwoPhase) failures.push(`ch07 toy: ${JSON.stringify(c)}`);
          await page.screenshot(join(ARTIFACTS, "learn-ch07-1440.png"), true);
        }
        await page.screenshot(join(ARTIFACTS, `cdp-${vp.name}${route === "/" ? "-home" : route.replace(/\//g, "-")}.png`), false);

        await sleep(200);
        r.consoleErrors = [...page.consoleErrors];
        r.logErrors = [...page.logErrors];
        r.pageErrors = [...page.pageErrors];
        r.httpErrors = [...page.httpErrors];
        if (r.consoleErrors.length > 0) failures.push(`${r.consoleErrors.length} console.error`);
        if (r.logErrors.length > 0) failures.push(`${r.logErrors.length} Log error entries`);
        if (r.pageErrors.length > 0) failures.push(`${r.pageErrors.length} pageerror`);
        results.push(r);
        console.log(`${failures.length === 0 ? "PASS" : "FAIL"} ${vp.name.padEnd(4)} ${route}${failures.length ? "  -> " + failures.join("; ") : ""}`);
      } finally {
        page.dispose();
        await cdp.send("Target.closeTarget", { targetId }).catch(() => undefined);
      }
    }
  }

  cdp.close();
  const failed = results.filter((r) => r.failures.length > 0);
  writeFileSync(join(ARTIFACTS, "cdp-audit.json"), JSON.stringify({ base: BASE, runs: results.length, failed: failed.length, extras, results }, null, 2));
  console.log(`\n${results.length - failed.length}/${results.length} route x viewport runs passed; report ${join(ARTIFACTS, "cdp-audit.json")}`);
  return failed.length === 0 ? 0 : 1;
};

let code = 1;
try {
  code = await main();
} catch (error) {
  console.error("cdp-audit crashed:", error);
  code = 2;
} finally {
  killChrome();
}
process.exit(code);
