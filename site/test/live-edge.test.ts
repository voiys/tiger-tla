/**
 * V-02..V-08, V-10..V-14 (DS G-02..G-07): black-box HTTP checks against a LIVE
 * `bunx alchemy dev` (zero JS, plain fetch like curl).
 *
 *   V01_BASE_URL=http://localhost:1337 bun test test/live-edge.test.ts
 *
 * Skipped when V01_BASE_URL is unset so `bun test` stays hermetic.
 * Writes OG PNGs to $V01_ARTIFACTS (default /tmp/screenshots/v01) and the
 * created share ids to $V01_ARTIFACTS/share-ids.json for the browser audit.
 */
import { beforeAll, describe, expect, test } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const BASE = process.env.V01_BASE_URL ?? "";
const ARTIFACTS = process.env.V01_ARTIFACTS ?? "/tmp/screenshots/v01";
const live = BASE !== "";

const HTML_ROUTES = ["/", "/learn", "/learn/01-states", "/docs", "/docs/reference/cli", "/playground"] as const;
const NOT_FOUND = [
  "/nonexistent",
  "/nonexistent-page",
  "/learn/99-nope",
  "/learn/99-invalid",
  "/docs/reference/nope",
  "/docs/reference/missing",
  "/p/doesnotexist",
  "/p/nonexistent1",
] as const;
const NOT_FOUND_NON_HTML = ["/api/share/nonexistent1", "/og/p/nonexistent1.png"] as const;
const BROWSER_ACCEPT = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8";
const TWITTERBOT = "Twitterbot/1.0";
const SUBCOMMANDS = ["ttla", "mcp", "skill", "explain", "fix", "pcal", "conform", "mutate", "suite", "typecheck", "lsp", "debug", "java"] as const;
const EXIT_CODES = ["0", "1", "10", "11", "12", "13", "20", "21", "22", "23", "24", "150", "151", "255"] as const;

const url = (path: string): string => new URL(path, BASE).href;
/** Same path on the live server, whatever origin the page printed. */
const local = (absolute: string): string => {
  const u = new URL(absolute);
  return url(u.pathname + u.search);
};

const get = (path: string, init: RequestInit = {}): Promise<Response> => fetch(url(path), { redirect: "manual", ...init });

const decodeEntities = (s: string): string =>
  s
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&#x27;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");

const metaContent = (html: string, attr: "name" | "property", key: string): string | null => {
  const re = new RegExp(`<meta\\s+${attr}="${key.replace(/[.:]/g, (c) => `\\${c}`)}"\\s+content="([^"]*)"\\s*/?>`, "i");
  const m = re.exec(html);
  return m?.[1] === undefined ? null : decodeEntities(m[1]);
};

const titleOf = (html: string): string | null => {
  const m = /<title>([^<]*)<\/title>/i.exec(html);
  return m?.[1] === undefined ? null : decodeEntities(m[1]);
};

const canonicalOf = (html: string): string | null => /<link\s+rel="canonical"\s+href="([^"]+)"/i.exec(html)?.[1] ?? null;

const jsonLdBlocks = (html: string): Array<unknown> =>
  [...html.matchAll(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/g)].map((m) => JSON.parse(m[1] ?? "") as unknown);

/** Text inside `<div id="root">` up to the first script tag after it. */
const rootFallback = (html: string): string => {
  const start = html.indexOf('<div id="root">');
  if (start === -1) return "";
  const rest = html.slice(start);
  const end = rest.search(/<script\b/);
  return end === -1 ? rest : rest.slice(0, end);
};

const visibleText = (fragment: string): string => fragment.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();

const pngInfo = (bytes: Uint8Array): { magic: string; ihdr: string; width: number; height: number } => {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    magic: [...bytes.slice(0, 8)].map((b) => b.toString(16).padStart(2, "0")).join(""),
    ihdr: new TextDecoder().decode(bytes.slice(12, 16)),
    width: view.getUint32(16),
    height: view.getUint32(20),
  };
};

const VALID_SPEC = `---- MODULE V01Share ----
VARIABLE x
Init == x = 0
Next == x < 3 /\\ x' = x + 1
Safe == x <= 3
====
`;
const VALID_CFG = "INIT Init\nNEXT Next\nINVARIANT Safe\n";

interface Created {
  readonly id: string;
  readonly url: string;
  readonly ogUrl: string;
  readonly createdAt: string;
}

const postShare = (body: unknown, raw?: string): Promise<Response> =>
  fetch(url("/api/share"), {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: raw ?? JSON.stringify(body),
  });

let share: Created;
let xssShare: Created;

describe.skipIf(!live)("live edge (alchemy dev)", () => {
  beforeAll(async () => {
    mkdirSync(ARTIFACTS, { recursive: true });
    const res = await postShare({ title: "V-01 live share", spec: VALID_SPEC, cfg: VALID_CFG, flags: { deadlock: false, symbolic: false, symmetry: false } });
    if (res.status !== 201) throw new Error(`POST /api/share returned ${res.status}: ${await res.text()}`);
    share = (await res.json()) as Created;
    const xss = await postShare({
      title: "<script>alert(1)</script>",
      spec: "---- MODULE X ----\n</script><img src=x onerror=alert(1)>\n\u2028\u2029<!--\n====\n",
      cfg: "INIT Init\n</script><svg onload=alert(2)>",
    });
    if (xss.status !== 201) throw new Error(`XSS POST /api/share returned ${xss.status}: ${await xss.text()}`);
    xssShare = (await xss.json()) as Created;
    writeFileSync(join(ARTIFACTS, "share-ids.json"), JSON.stringify({ share, xssShare }, null, 2));
  });

  describe("V-02 G-02 edge HTML + crawler meta (no JS)", () => {
    const seenTitles = new Set<string>();
    for (const route of HTML_ROUTES) {
      test(route, async () => {
        const res = await get(route);
        expect(res.status).toBe(200);
        expect(res.headers.get("content-type") ?? "").toContain("text/html");
        const html = await res.text();
        const title = titleOf(html);
        expect(title).not.toBeNull();
        expect(seenTitles.has(title ?? "")).toBe(false);
        seenTitles.add(title ?? "");
        expect((metaContent(html, "name", "description") ?? "").length).toBeGreaterThan(20);
        const canonical = canonicalOf(html);
        expect(canonical).not.toBeNull();
        expect(new URL(canonical ?? "").pathname).toBe(route);
        expect(metaContent(html, "property", "og:title")).toBe(title);
        expect((metaContent(html, "property", "og:description") ?? "").length).toBeGreaterThan(20);
        expect(metaContent(html, "property", "og:image") ?? "").toMatch(/^https?:\/\/.+\.png$/);
        expect(metaContent(html, "name", "twitter:card")).toBe("summary_large_image");
        const ld = jsonLdBlocks(html);
        expect(ld.length).toBeGreaterThan(0);
        for (const block of ld) expect((block as Record<string, unknown>)["@context"]).toBe("https://schema.org");
        const fallback = rootFallback(html);
        expect(fallback).toMatch(/<main\b/);
        const mainText = visibleText(/<main\b[\s\S]*?<\/main>/.exec(fallback)?.[0] ?? "");
        expect(mainText.length).toBeGreaterThan(80);
      });
    }
  });

  describe("V-03 G-02 Twitterbot sees complete cards, og:image is a live PNG", () => {
    const routes = (): Array<string> => [...HTML_ROUTES, "/learn/04-sets-functions", new URL(share.url).pathname];
    test("all routes + fresh /p/:id", async () => {
      for (const route of routes()) {
        const res = await get(route, { headers: { "user-agent": TWITTERBOT } });
        expect({ route, status: res.status }).toEqual({ route, status: 200 });
        const html = await res.text();
        for (const [attr, key] of [
          ["property", "og:title"],
          ["property", "og:description"],
          ["property", "og:image"],
          ["name", "twitter:title"],
          ["name", "twitter:description"],
          ["name", "twitter:image"],
        ] as const) {
          expect({ route, key, present: (metaContent(html, attr, key) ?? "").length > 0 }).toEqual({ route, key, present: true });
        }
        expect({ route, card: metaContent(html, "name", "twitter:card") }).toEqual({ route, card: "summary_large_image" });
        const image = metaContent(html, "property", "og:image") ?? "";
        expect(new URL(image).protocol).toMatch(/^https?:$/);
        const png = await fetch(local(image));
        expect({ route, image, status: png.status, type: png.headers.get("content-type") }).toEqual({ route, image, status: 200, type: "image/png" });
        const info = pngInfo(new Uint8Array(await png.arrayBuffer()));
        expect({ route, w: info.width, h: info.height }).toEqual({ route, w: 1200, h: 630 });
      }
    });
  });

  describe("V-04 G-03 real 404s", () => {
    for (const route of NOT_FOUND) {
      test(`${route} -> 404 + noindex`, async () => {
        const res = await get(route);
        expect(res.status).toBe(404);
        const html = await res.text();
        expect(html).toMatch(/<meta\s+name="robots"\s+content="noindex[^"]*"\s*\/?>/);
      });
    }
    for (const route of NOT_FOUND_NON_HTML) {
      test(`${route} -> 404`, async () => {
        expect((await get(route)).status).toBe(404);
      });
    }
  });

  describe("V-05/V-06 G-04 markdown negotiation + .md mirrors", () => {
    const negotiated = ["/", "/learn", "/learn/01-states", "/docs/reference/cli"];
    for (const accept of ["text/markdown", "text/markdown, */*", "text/markdown, text/html;q=0.8"]) {
      test(`Accept: ${accept}`, async () => {
        for (const route of negotiated) {
          const res = await get(route, { headers: { accept } });
          expect({ route, accept, status: res.status }).toEqual({ route, accept, status: 200 });
          expect({ route, type: res.headers.get("content-type") }).toEqual({ route, type: "text/markdown; charset=utf-8" });
          expect({ route, vary: (res.headers.get("vary") ?? "").toLowerCase() }).toEqual({ route, vary: "accept" });
          const md = await res.text();
          expect({ route, frontmatter: md.startsWith("---\n") }).toEqual({ route, frontmatter: true });
        }
      });
    }
    for (const accept of [BROWSER_ACCEPT, "text/html,application/xhtml+xml,*/*", "text/markdown;q=0.1, text/html"]) {
      test(`browser Accept: ${accept}`, async () => {
        for (const route of negotiated) {
          const res = await get(route, { headers: { accept } });
          expect({ route, status: res.status }).toEqual({ route, status: 200 });
          expect({ route, html: (res.headers.get("content-type") ?? "").startsWith("text/html") }).toEqual({ route, html: true });
          expect({ route, vary: (res.headers.get("vary") ?? "").toLowerCase().includes("accept") }).toEqual({ route, vary: true });
        }
      });
    }
    for (const mirror of ["/index.md", "/learn.md", "/learn/01-states.md", "/docs/reference/cli.md", "/playground.md", "/docs.md"]) {
      test(`${mirror} 200 text/markdown, single frontmatter`, async () => {
        const res = await get(mirror);
        expect(res.status).toBe(200);
        expect(res.headers.get("content-type")).toBe("text/markdown; charset=utf-8");
        const md = await res.text();
        expect(md.startsWith("---\n")).toBe(true);
        const fences = md.split("\n").filter((line) => line === "---").length;
        // one frontmatter = exactly two `---` lines, and both before the first heading
        const firstHeading = md.split("\n").findIndex((line) => line.startsWith("# "));
        const fenceIdx = md.split("\n").flatMap((line, i) => (line === "---" ? [i] : []));
        expect({ mirror, fences }).toEqual({ mirror, fences: 2 });
        expect((fenceIdx[1] ?? Infinity) < firstHeading).toBe(true);
        expect((md.match(/^title: /gm) ?? []).length).toBe(1);
      });
    }
  });

  describe("V-07/V-08 G-05 agent + crawl discovery", () => {
    const TYPES: Record<string, string> = {
      "/llms.txt": "text/plain; charset=utf-8",
      "/llms-full.txt": "text/plain; charset=utf-8",
      "/robots.txt": "text/plain; charset=utf-8",
      "/sitemap.xml": "application/xml; charset=utf-8",
      "/skill.md": "text/markdown; charset=utf-8",
    };
    for (const [path, type] of Object.entries(TYPES)) {
      test(`${path} 200 ${type}`, async () => {
        const res = await get(path);
        expect(res.status).toBe(200);
        expect(res.headers.get("content-type")).toBe(type);
        expect((await res.text()).length).toBeGreaterThan(40);
      });
    }

    test("/skill.md <= 3500 tokens (3 estimators), all subcommands and 14 exit codes", async () => {
      const text = await (await get("/skill.md")).text();
      const byChars = Math.ceil(text.length / 4);
      const words = text.split(/\s+/).filter(Boolean).length;
      const byWords = Math.ceil(words * 1.35);
      // GPT-style pre-tokenizer split (words, numbers, punctuation runs, spaces)
      const byPretok = (text.match(/'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu) ?? []).length;
      writeFileSync(join(ARTIFACTS, "skill-tokens.json"), JSON.stringify({ chars: text.length, byChars, words, byWords, byPretok }, null, 2));
      expect(byChars).toBeLessThanOrEqual(3500);
      expect(byWords).toBeLessThanOrEqual(3500);
      expect(byPretok).toBeLessThanOrEqual(3500);
      for (const sub of SUBCOMMANDS) expect({ sub, present: new RegExp(`\\b${sub}\\b`).test(text) }).toEqual({ sub, present: true });
      for (const code of EXIT_CODES) expect({ code, present: new RegExp(`(^|[^0-9])${code}([^0-9]|$)`, "m").test(text) }).toEqual({ code, present: true });
    });

    test("robots.txt allows crawl and points at the sitemap", async () => {
      const text = await (await get("/robots.txt")).text();
      expect(text).toMatch(/User-agent: \*/);
      expect(text).toMatch(/Sitemap: https?:\/\/\S+\/sitemap\.xml/);
    });

    test("every URL in /sitemap.xml and /llms.txt returns 200", async () => {
      const sitemap = await (await get("/sitemap.xml")).text();
      const llms = await (await get("/llms.txt")).text();
      const fromSitemap = [...sitemap.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1] ?? "");
      const fromLlms = [...llms.matchAll(/\]\((https?:\/\/[^)\s]+)\)/g)].map((m) => m[1] ?? "");
      expect(fromSitemap.length).toBeGreaterThanOrEqual(20);
      expect(fromLlms.length).toBeGreaterThanOrEqual(20);
      const all = [...new Set([...fromSitemap, ...fromLlms])];
      // Site URLs carry the request origin; anything else is an outbound link
      // (e.g. the GitHub repo) and is fetched as-is, following redirects.
      const siteOrigin = new URL(fromSitemap[0] ?? BASE).origin;
      const internal = all.filter((href) => new URL(href).origin === siteOrigin);
      const external = all.filter((href) => new URL(href).origin !== siteOrigin);
      expect(internal.length).toBeGreaterThanOrEqual(20);
      const bad: Array<string> = [];
      for (const href of internal) {
        const res = await fetch(local(href), { redirect: "manual" });
        if (res.status !== 200) bad.push(`${res.status} ${href}`);
        await res.arrayBuffer();
      }
      for (const href of external) {
        const res = await fetch(href, { redirect: "follow" });
        if (res.status !== 200) bad.push(`${res.status} ${href} (external)`);
        await res.arrayBuffer();
      }
      writeFileSync(join(ARTIFACTS, "crawl-urls.json"), JSON.stringify({ count: all.length, internal: internal.length, external, bad, all }, null, 2));
      expect(bad).toEqual([]);
    });
  });

  describe("V-10..V-13 G-06 share KV CRUD, caps, XSS", () => {
    test("V-10 POST 201 -> GET /api/share/:id 200 -> GET /p/:id 200", async () => {
      expect(share.id).toMatch(/^[A-Za-z0-9_-]{8,16}$/);
      expect(new URL(share.url).pathname).toBe(`/p/${share.id}`);
      expect(new URL(share.ogUrl).pathname).toBe(`/og/p/${share.id}.png`);
      expect(Number.isNaN(Date.parse(share.createdAt))).toBe(false);

      const api = await get(`/api/share/${share.id}`);
      expect(api.status).toBe(200);
      const record = (await api.json()) as { spec: string; cfg: string; title: string; id: string };
      expect({ id: record.id, spec: record.spec, cfg: record.cfg, title: record.title }).toEqual({ id: share.id, spec: VALID_SPEC, cfg: VALID_CFG, title: "V-01 live share" });

      const page = await get(`/p/${share.id}`);
      expect(page.status).toBe(200);
      const html = await page.text();
      expect(titleOf(html) ?? "").toContain("V-01 live share");
      expect(metaContent(html, "property", "og:title") ?? "").toContain("V-01 live share");
      expect(new URL(metaContent(html, "property", "og:image") ?? "").pathname).toBe(`/og/p/${share.id}.png`);
      const initial = /<script type="application\/json" id="tiger-initial-share">([\s\S]*?)<\/script>/.exec(html)?.[1];
      expect(initial).toBeDefined();
      const parsed = JSON.parse(initial ?? "") as { spec: string; cfg: string };
      expect({ spec: parsed.spec, cfg: parsed.cfg }).toEqual({ spec: VALID_SPEC, cfg: VALID_CFG });
    });

    test("V-11 size caps -> 413 PAYLOAD_TOO_LARGE", async () => {
      const cases: Array<[string, unknown, string | undefined]> = [
        ["spec 64KiB+1", { spec: "a".repeat(64 * 1024 + 1), cfg: "" }, undefined],
        ["cfg 16KiB+1", { spec: VALID_SPEC, cfg: "a".repeat(16 * 1024 + 1) }, undefined],
        ["title 121 chars", { spec: VALID_SPEC, cfg: VALID_CFG, title: "t".repeat(121) }, undefined],
        ["body > 96KiB", null, JSON.stringify({ spec: VALID_SPEC, cfg: VALID_CFG, pad: "x".repeat(97 * 1024) })],
      ];
      for (const [label, body, raw] of cases) {
        const res = await postShare(body, raw);
        const json = (await res.json()) as { code?: string };
        expect({ label, status: res.status, code: json.code }).toEqual({ label, status: 413, code: "PAYLOAD_TOO_LARGE" });
      }
      const atCap = await postShare({ spec: VALID_SPEC, cfg: VALID_CFG, title: "t".repeat(120) });
      expect(atCap.status).toBe(201);
    });

    test("V-12 malformed JSON / missing spec -> 400", async () => {
      for (const [label, raw] of [
        ["invalid json", "{not json"],
        ["missing spec", JSON.stringify({ cfg: VALID_CFG })],
        ["empty spec", JSON.stringify({ spec: "   ", cfg: "" })],
        ["spec not string", JSON.stringify({ spec: 42, cfg: "" })],
      ] as const) {
        const res = await postShare(null, raw);
        expect({ label, status: res.status }).toEqual({ label, status: 400 });
      }
    });

    test("V-13 hostile share is escaped on /p/:id (no breakout)", async () => {
      const page = await get(`/p/${xssShare.id}`);
      expect(page.status).toBe(200);
      const html = await page.text();
      writeFileSync(join(ARTIFACTS, "xss-share.html"), html);
      expect(html).not.toContain("<script>alert(1)</script>");
      expect(html).not.toContain("<img src=x onerror");
      expect(html).not.toContain("<svg onload");
      expect(html).not.toMatch(/<script>alert/i);
      // every literal </script> must close a script the page itself opened
      const opens = (html.match(/<script\b/gi) ?? []).length;
      const closes = (html.match(/<\/script>/gi) ?? []).length;
      expect(closes).toBe(opens);
      const initial = /<script type="application\/json" id="tiger-initial-share">([\s\S]*?)<\/script>/.exec(html)?.[1] ?? "";
      expect(initial).not.toMatch(/<\/script/i);
      expect(initial).not.toContain("<!--");
      const parsed = JSON.parse(initial) as { title: string; spec: string; cfg: string };
      expect(parsed.title).toBe("<script>alert(1)</script>");
      expect(parsed.spec).toContain("</script><img src=x onerror=alert(1)>");
      expect(titleOf(html)).toContain("<script>alert(1)</script>");
      expect(/<title>[^<]*<\/title>/.test(html)).toBe(true);
    });
  });

  describe("V-14 G-07 1200x630 edge PNG OG cards", () => {
    const save: Record<string, string> = {
      "/og/page/home.png": "og-home-final.png",
      "/og/page/learn-01-states.png": "og-learn-01-states.png",
      "/og/page/learn-04-sets-functions.png": "og-learn-04-sets-functions.png",
      "/og/page/docs-reference-cli.png": "og-docs-reference-cli.png",
    };
    test("page cards + share card", async () => {
      const targets = [...Object.keys(save), `/og/p/${share.id}.png`];
      for (const path of targets) {
        const res = await get(path);
        expect({ path, status: res.status, type: res.headers.get("content-type") }).toEqual({ path, status: 200, type: "image/png" });
        expect({ path, cache: (res.headers.get("cache-control") ?? "").length > 0 }).toEqual({ path, cache: true });
        const bytes = new Uint8Array(await res.arrayBuffer());
        const info = pngInfo(bytes);
        expect({ path, ...info }).toEqual({ path, magic: "89504e470d0a1a0a", ihdr: "IHDR", width: 1200, height: 630 });
        writeFileSync(join(ARTIFACTS, save[path] ?? "og-share-final.png"), bytes);
      }
    });
  });
});
