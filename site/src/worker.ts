/**
 * Edge Worker dispatcher (owned by P-01). DESIGN_SPEC §1.4.
 *
 * Only the paths in alchemy.run.ts `runWorkerFirst` plus requests that match
 * no static asset (`notFoundHandling: "none"`) reach this Worker; everything
 * else is served straight from env.ASSETS with public/_headers.
 *
 *   /api/health                 GET   -> JSON health
 *   /api/share                  POST  -> P-05 handleSharePost
 *   /api/share/:id              GET   -> P-05 handleShareGet
 *   /api/*  (anything else)           -> JSON 404
 *   /og/*                       GET   -> P-06 handleOgRequest (owns its own 404s)
 *   /skill.md /llms.txt /llms-full.txt /robots.txt /sitemap.xml -> P-06 text
 *   *.md mirrors (/index.md, /learn/01-states.md, ...)          -> P-06 markdown
 *   page routes (Accept prefers text/markdown)                  -> P-06 markdown + Vary
 *   page routes (HTML)          -> SPA shell from ASSETS + P-06 injectEdgeMeta
 *                                  (status from RouteMeta: real 404s, AR-READ-02)
 *   missing files (/x.js, /favicon.ico)                         -> text/plain 404
 *
 * Paths are canonicalised first: `/learn/` and `//learn` 301 to `/learn`.
 * Errors are never swallowed: anything thrown is logged with the request and
 * answered with a 500 (JSON under /api/*).
 */
import type { ExecutionContext } from "@cloudflare/workers-types";

import {
  SITE_VERSION,
  normalizeSitePath,
  parseMarkdownPath,
  parseSitePath,
  type EdgeContext,
  type SiteRoute,
  type WorkerEnv,
} from "./contracts.ts";
import { SKILL_MD, buildAgentSkillsIndex, buildLlmsFullTxt, buildLlmsTxt } from "./content/agent/index.ts";
import { CONTENT_SIGNAL, buildAgentLinkHeader, estimateMarkdownTokens, handleMarkdownRoute, wantsMarkdown } from "./server/markdown.ts";
import { handleOgRequest } from "./server/og.ts";
import { injectEdgeMeta, renderRobotsTxt, renderSitemapXml, resolveRouteMeta } from "./server/seo.ts";
import { handleShareGet, handleSharePost } from "./server/share.ts";

const LOCAL_HOSTNAMES = new Set(["localhost", "127.0.0.1", "[::1]", "0.0.0.0"]);

/** env.SITE_ORIGIN in production; the request origin on localhost (alchemy dev). */
const resolveOrigin = (env: WorkerEnv, url: URL): string => {
  if (LOCAL_HOSTNAMES.has(url.hostname) || url.hostname.endsWith(".localhost")) return url.origin;
  const configured = env.SITE_ORIGIN?.trim() ?? "";
  return configured === "" ? url.origin : configured.replace(/\/+$/, "");
};

// --- responses ----------------------------------------------------------------

const textResponse = (
  body: string,
  contentType: string,
  init: { readonly status?: number; readonly headers?: Readonly<Record<string, string>> } = {},
): Response =>
  new Response(body, {
    status: init.status ?? 200,
    headers: { "content-type": contentType, "x-content-type-options": "nosniff", ...init.headers },
  });

const jsonResponse = (status: number, body: unknown, headers: Readonly<Record<string, string>> = {}): Response =>
  textResponse(JSON.stringify(body), "application/json; charset=utf-8", {
    status,
    headers: { "cache-control": "no-store", ...headers },
  });

const methodNotAllowed = (allowed: ReadonlyArray<string>, isApi: boolean): Response =>
  isApi
    ? jsonResponse(405, { error: "Method not allowed", code: "METHOD_NOT_ALLOWED" }, { allow: allowed.join(", ") })
    : textResponse("Method not allowed\n", "text/plain; charset=utf-8", {
        status: 405,
        headers: { allow: allowed.join(", ") },
      });

const redirect = (status: 301 | 308, location: string): Response =>
  new Response(null, { status, headers: { location, "cache-control": "public, max-age=3600" } });

/** Re-wraps a response (handler responses may carry immutable headers). */
const withHeaders = (response: Response, mutate: (headers: Headers) => void): Response => {
  const headers = new Headers(response.headers);
  mutate(headers);
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
};

const withVaryAccept = (response: Response): Response =>
  withHeaders(response, (headers) => {
    const vary = headers.get("vary");
    const values = vary === null ? [] : vary.split(",").map((value) => value.trim().toLowerCase());
    if (!values.includes("accept") && !values.includes("*")) headers.set("vary", vary === null ? "Accept" : `${vary}, Accept`);
  });

// --- routes -------------------------------------------------------------------

const isApiPath = (path: string): boolean => path === "/api" || path.startsWith("/api/");

const handleApi = async (edge: EdgeContext, method: string, path: string): Promise<Response> => {
  if (path === "/api/health") {
    if (method !== "GET" && method !== "HEAD") return methodNotAllowed(["GET", "HEAD"], true);
    return jsonResponse(200, { ok: true, version: SITE_VERSION, kvBound: Boolean(edge.env.SHARES_KV) });
  }
  if (path === "/api/share") {
    if (method !== "POST") return methodNotAllowed(["POST"], true);
    return handleSharePost(edge);
  }
  const shareMatch = /^\/api\/share\/([^/]+)$/.exec(path);
  if (shareMatch !== null) {
    if (method !== "GET" && method !== "HEAD") return methodNotAllowed(["GET", "HEAD"], true);
    let id: string;
    try {
      id = decodeURIComponent(shareMatch[1] ?? "");
    } catch {
      return jsonResponse(400, { error: "Invalid share id", code: "INVALID_ID" });
    }
    return handleShareGet(edge, id);
  }
  return jsonResponse(404, { error: "Not found", code: "NOT_FOUND", path });
};

/** Routes that answer Markdown to `Accept: text/markdown` (DESIGN_SPEC §1.4). */
const isNegotiable = (route: SiteRoute): boolean => {
  switch (route._tag) {
    case "Home":
    case "LearnIndex":
    case "LearnChapter":
    case "DocsIndex":
    case "DocsArticle":
    case "Playground":
      return true;
    case "SharedPlayground":
    case "NotFound":
      return false;
  }
};

/** index.html from ASSETS. Fetch "/" (not "/index.html", which 307s to "/"). */
const fetchShellHtml = async (edge: EdgeContext): Promise<string> => {
  const response = await edge.env.ASSETS.fetch(
    new Request(new URL("/", edge.request.url), { method: "GET", headers: { accept: "text/html" } }),
  );
  if (!response.ok) {
    throw new Error(`SPA shell fetch from ASSETS returned HTTP ${response.status} ${response.statusText}`);
  }
  return response.text();
};

const renderHtmlRoute = async (edge: EdgeContext, route: SiteRoute): Promise<Response> => {
  const [shellHtml, meta] = await Promise.all([fetchShellHtml(edge), resolveRouteMeta(edge, route)]);
  return textResponse(injectEdgeMeta(shellHtml, meta, edge.origin), "text/html; charset=utf-8", {
    status: meta.status,
    headers: {
      "cache-control": meta.status === 404 ? "no-store" : "public, max-age=0, must-revalidate",
      "referrer-policy": "strict-origin-when-cross-origin",
      "content-signal": CONTENT_SIGNAL,
      link: buildAgentLinkHeader(edge.origin, meta.markdownAlternatePath),
      vary: "Accept",
    },
  });
};

const AGENT_CACHE = { "cache-control": "public, max-age=300" } as const;
const SEO_CACHE = { "cache-control": "public, max-age=3600" } as const;

const dispatch = async (edge: EdgeContext): Promise<Response> => {
  const { request, url } = edge;
  const method = request.method.toUpperCase();
  const rawPath = url.pathname;

  if (isApiPath(rawPath)) return handleApi(edge, method, normalizeSitePath(rawPath));

  if (rawPath.startsWith("/og/")) {
    if (method !== "GET" && method !== "HEAD") return methodNotAllowed(["GET", "HEAD"], false);
    return handleOgRequest(edge);
  }

  if (method !== "GET" && method !== "HEAD") return methodNotAllowed(["GET", "HEAD"], false);

  const path = normalizeSitePath(rawPath);
  if (path !== rawPath) return redirect(301, `${path}${url.search}`);

  switch (path) {
    case "/skill.md":
    case "/.well-known/agent-skills/tiger-tla/SKILL.md":
      return textResponse(SKILL_MD, "text/markdown; charset=utf-8", {
        headers: {
          ...AGENT_CACHE,
          "content-signal": CONTENT_SIGNAL,
          "x-markdown-tokens": estimateMarkdownTokens(SKILL_MD),
          link: buildAgentLinkHeader(edge.origin),
        },
      });
    case "/.well-known/agent-skills/index.json":
      return textResponse(await buildAgentSkillsIndex(edge.origin), "application/json; charset=utf-8", {
        headers: {
          ...AGENT_CACHE,
          "content-signal": CONTENT_SIGNAL,
          link: buildAgentLinkHeader(edge.origin),
        },
      });
    case "/llms.txt":
      return textResponse(buildLlmsTxt(edge.origin), "text/plain; charset=utf-8", {
        headers: {
          ...AGENT_CACHE,
          "content-signal": CONTENT_SIGNAL,
          link: buildAgentLinkHeader(edge.origin),
        },
      });
    case "/llms-full.txt":
      return textResponse(buildLlmsFullTxt(edge.origin), "text/plain; charset=utf-8", {
        headers: {
          ...AGENT_CACHE,
          "content-signal": CONTENT_SIGNAL,
          link: buildAgentLinkHeader(edge.origin),
        },
      });
    case "/robots.txt":
      return textResponse(renderRobotsTxt(edge.origin), "text/plain; charset=utf-8", { headers: SEO_CACHE });
    case "/sitemap.xml":
      return textResponse(renderSitemapXml(edge.origin), "application/xml; charset=utf-8", { headers: SEO_CACHE });
  }

  if (path.endsWith(".md")) {
    // Explicit Markdown mirrors; unknown ones get handleMarkdownRoute's Markdown 404.
    return handleMarkdownRoute(edge, parseMarkdownPath(path) ?? { _tag: "NotFound", path });
  }

  const lastSegment = path.slice(path.lastIndexOf("/") + 1);
  if (lastSegment.includes(".")) {
    // A file that is not in ASSETS (e.g. /favicon.ico, a stale /assets/*.js chunk).
    return textResponse(`Not found: ${path}\n`, "text/plain; charset=utf-8", {
      status: 404,
      headers: { "cache-control": "no-store" },
    });
  }

  const route = parseSitePath(path, url.search);
  if (isNegotiable(route) && wantsMarkdown(request)) return withVaryAccept(await handleMarkdownRoute(edge, route));
  return renderHtmlRoute(edge, route);
};

const internalError = (request: Request): Response => {
  const path = new URL(request.url).pathname;
  return isApiPath(path)
    ? jsonResponse(500, { error: "Internal error", code: "INTERNAL_ERROR" })
    : textResponse("Internal error\n", "text/plain; charset=utf-8", {
        status: 500,
        headers: { "cache-control": "no-store" },
      });
};

export default {
  async fetch(request: Request, env: WorkerEnv, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    const edge: EdgeContext = { request, url, env, ctx, origin: resolveOrigin(env, url) };
    let response: Response;
    try {
      response = await dispatch(edge);
    } catch (error) {
      console.error(`[tiger-tla] ${request.method} ${url.pathname}${url.search} failed:`, error);
      response = internalError(request);
    }
    if (request.method.toUpperCase() === "HEAD") {
      void response.body?.cancel();
      return new Response(null, { status: response.status, statusText: response.statusText, headers: response.headers });
    }
    return response;
  },
};
