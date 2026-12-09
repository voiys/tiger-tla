/**
 * Share API tests (P-05). Lives under the page dir because P-05 owns no file in
 * src/server besides share.ts. Run: `bun test src/pages/playground`.
 */
import { describe, expect, test } from "bun:test";
import type { ExecutionContext, KVNamespace } from "@cloudflare/workers-types";

import { SHARE_LIMITS, type EdgeContext, type ShareCreateResponse, type ShareRecord, type WorkerEnv } from "../../contracts.ts";
import { fallbackTitle, getShareRecord, handleShareGet, handleSharePost, shareKey } from "../../server/share.ts";
import { LegacyAssetError, toPresetCatalog } from "./legacy.ts";
import {
  createShare,
  decodeLegacySpec,
  encodeLegacySpec,
  fetchShare,
  INITIAL_SHARE_ELEMENT_ID,
  measureShare,
  readEmbeddedShare,
  readHashSource,
  shareOverLimit,
} from "./source.ts";

const ORIGIN = "https://tiger.test";

interface MockKv {
  readonly store: Map<string, string>;
  readonly kv: KVNamespace;
  reads: number;
  failPut: boolean;
  failGet: boolean;
}

const makeKv = (): MockKv => {
  const store = new Map<string, string>();
  const mock: MockKv = {
    store,
    reads: 0,
    failPut: false,
    failGet: false,
    kv: undefined as unknown as KVNamespace,
  };
  const kv = {
    get: async (key: string, type?: string) => {
      mock.reads += 1;
      if (mock.failGet) throw new Error("KV get exploded: secret-binding-id");
      const value = store.get(key);
      if (value === undefined) return null;
      return type === "json" ? JSON.parse(value) : value;
    },
    put: async (key: string, value: string) => {
      if (mock.failPut) throw new Error("KV put exploded");
      store.set(key, value);
    },
  };
  (mock as { kv: KVNamespace }).kv = kv as unknown as KVNamespace;
  return mock;
};

const edgeFor = (request: Request, kv: MockKv): EdgeContext => {
  const env: WorkerEnv = {
    ASSETS: { fetch: async () => new Response("asset") },
    SHARES_KV: kv.kv,
  };
  return {
    request,
    url: new URL(request.url),
    env,
    ctx: {} as ExecutionContext,
    origin: ORIGIN,
  };
};

const post = (body: BodyInit | null, headers: Record<string, string> = { "content-type": "application/json" }): Request =>
  new Request(`${ORIGIN}/api/share`, { method: "POST", body, headers });

const SPEC = "---- MODULE Counter ----\nVARIABLE x\nInit == x = 0\nNext == x' = x + 1\n====\n";
const CFG = "INIT Init\nNEXT Next\n";

describe("POST /api/share", () => {
  test("valid create -> 201, then GET readback -> 200 with immutable cache", async () => {
    const kv = makeKv();
    const res = await handleSharePost(edgeFor(post(JSON.stringify({ title: "Counter", spec: SPEC, cfg: CFG })), kv));
    expect(res.status).toBe(201);
    const created = (await res.json()) as ShareCreateResponse;
    expect(created.id).toMatch(/^[A-Za-z0-9_-]{10}$/);
    expect(created.id).toMatch(SHARE_LIMITS.ID_PATTERN);
    expect(created.url).toBe(`${ORIGIN}/p/${created.id}`);
    expect(created.ogUrl).toBe(`${ORIGIN}/og/p/${created.id}.png`);
    expect(Number.isNaN(Date.parse(created.createdAt))).toBe(false);
    expect(kv.store.has(shareKey(created.id))).toBe(true);

    const get = await handleShareGet(edgeFor(new Request(`${ORIGIN}/api/share/${created.id}`), kv), created.id);
    expect(get.status).toBe(200);
    expect(get.headers.get("cache-control")).toBe("public, max-age=31536000, immutable");
    const record = (await get.json()) as ShareRecord;
    expect(record).toEqual({
      id: created.id,
      title: "Counter",
      spec: SPEC,
      cfg: CFG,
      flags: { deadlock: true, symbolic: false, symmetry: false },
      createdAt: created.createdAt,
    });
    expect(await getShareRecord(edgeFor(post(null), kv).env, created.id)).toEqual(record);
  });

  test("same input gives the same id; a different cfg gives a different id", async () => {
    const kv = makeKv();
    const body = { title: "Counter", spec: SPEC, cfg: CFG, flags: { deadlock: false, symbolic: false, symmetry: true } };
    const a = (await (await handleSharePost(edgeFor(post(JSON.stringify(body)), kv))).json()) as ShareCreateResponse;
    const b = (await (await handleSharePost(edgeFor(post(JSON.stringify(body)), kv))).json()) as ShareCreateResponse;
    expect(b.id).toBe(a.id);
    expect(b.createdAt).toBe(a.createdAt);
    const c = (await (await handleSharePost(edgeFor(post(JSON.stringify({ ...body, cfg: `${CFG}\n` })), kv))).json()) as ShareCreateResponse;
    expect(c.id).not.toBe(a.id);
  });

  test("blank title falls back to the MODULE name; title is stored as inert text", async () => {
    const kv = makeKv();
    const res = await handleSharePost(edgeFor(post(JSON.stringify({ spec: SPEC, cfg: CFG })), kv));
    const { id } = (await res.json()) as ShareCreateResponse;
    expect((JSON.parse(kv.store.get(shareKey(id)) ?? "{}") as ShareRecord).title).toBe("Counter");

    const evil = "</script><script>alert(1)</script>";
    const res2 = await handleSharePost(edgeFor(post(JSON.stringify({ title: evil, spec: SPEC, cfg: CFG })), kv));
    const { id: id2 } = (await res2.json()) as ShareCreateResponse;
    expect((JSON.parse(kv.store.get(shareKey(id2)) ?? "{}") as ShareRecord).title).toBe(evil);
  });

  test("> 64 KiB spec -> 413 (multi-byte: under 65536 chars, over 65536 bytes)", async () => {
    const kv = makeKv();
    const spec = "é".repeat(40_000); // 40k chars, 80k bytes
    const res = await handleSharePost(edgeFor(post(JSON.stringify({ spec, cfg: CFG })), kv));
    expect(res.status).toBe(413);
    expect(await res.json()).toMatchObject({ code: "PAYLOAD_TOO_LARGE", field: "spec" });
    expect(kv.store.size).toBe(0);
  });

  test("> 16 KiB cfg -> 413", async () => {
    const kv = makeKv();
    const res = await handleSharePost(edgeFor(post(JSON.stringify({ spec: SPEC, cfg: "x".repeat(16 * 1024 + 1) })), kv));
    expect(res.status).toBe(413);
    expect(await res.json()).toMatchObject({ code: "PAYLOAD_TOO_LARGE", field: "cfg" });
  });

  test("> 120 char title -> 413; 120 emoji title is fine", async () => {
    const kv = makeKv();
    const res = await handleSharePost(edgeFor(post(JSON.stringify({ title: "a".repeat(121), spec: SPEC, cfg: CFG })), kv));
    expect(res.status).toBe(413);
    expect(await res.json()).toMatchObject({ code: "PAYLOAD_TOO_LARGE", field: "title" });
    const ok = await handleSharePost(edgeFor(post(JSON.stringify({ title: "🐯".repeat(120), spec: SPEC, cfg: CFG })), kv));
    expect(ok.status).toBe(201);
  });

  test("body over 96 KiB -> 413 via Content-Length, lying Content-Length and chunked stream", async () => {
    const kv = makeKv();
    const huge = JSON.stringify({ spec: "x".repeat(200 * 1024), cfg: CFG });
    const declared = await handleSharePost(edgeFor(post(huge), kv));
    expect(declared.status).toBe(413);

    // Lying header: says 10 bytes, sends 200 KiB.
    const lying = await handleSharePost(
      edgeFor(post(huge, { "content-type": "application/json", "content-length": "10" }), kv),
    );
    expect(lying.status).toBe(413);

    // Chunked stream, no Content-Length: stops pulling once over the cap.
    let pulled = 0;
    const chunk = new TextEncoder().encode("x".repeat(16 * 1024));
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        pulled += 1;
        if (pulled > 1000) controller.close();
        else controller.enqueue(chunk);
      },
    });
    const chunked = await handleSharePost(edgeFor(new Request(`${ORIGIN}/api/share`, { method: "POST", body: stream }), kv));
    expect(chunked.status).toBe(413);
    expect(pulled).toBeLessThan(20);
    expect(kv.store.size).toBe(0);
  });

  test("invalid JSON -> 400", async () => {
    const res = await handleSharePost(edgeFor(post("{not json"), makeKv()));
    expect(res.status).toBe(400);
    expect(await res.json()).toMatchObject({ code: "INVALID_JSON" });
  });

  test("schema failures and empty spec -> 400", async () => {
    const kv = makeKv();
    for (const body of [
      [],
      "spec",
      { cfg: CFG },
      { spec: 42, cfg: CFG },
      { spec: SPEC, cfg: CFG, flags: { deadlock: "yes" } },
      { spec: SPEC, cfg: CFG, presetId: "../etc" },
    ]) {
      const res = await handleSharePost(edgeFor(post(JSON.stringify(body)), kv));
      expect(res.status).toBe(400);
    }
    const empty = await handleSharePost(edgeFor(post(JSON.stringify({ spec: "  \n ", cfg: CFG })), kv));
    expect(empty.status).toBe(400);
    expect(await empty.json()).toMatchObject({ code: "EMPTY_SPEC" });
    expect(kv.store.size).toBe(0);
  });

  test("KV write failure -> 503, never a 201 with a dead link", async () => {
    const kv = makeKv();
    kv.failPut = true;
    const res = await handleSharePost(edgeFor(post(JSON.stringify({ spec: SPEC, cfg: CFG })), kv));
    expect(res.status).toBe(503);
    const body = (await res.json()) as { error: string };
    expect(body).toMatchObject({ code: "KV_UNAVAILABLE", error: "Share storage is unavailable" });
    expect(body.error).not.toContain("exploded");
  });

  test("responses carry nosniff and JSON content type", async () => {
    const kv = makeKv();
    const created = await handleSharePost(edgeFor(post(JSON.stringify({ spec: SPEC, cfg: CFG })), kv));
    expect(created.headers.get("x-content-type-options")).toBe("nosniff");
    expect(created.headers.get("content-type")).toBe("application/json; charset=utf-8");
    const bad = await handleSharePost(edgeFor(post("{"), kv));
    expect(bad.headers.get("x-content-type-options")).toBe("nosniff");
  });

  test("fallback title from a huge MODULE name is clamped to the title cap", async () => {
    const name = `M${"x".repeat(300)}`;
    expect(Array.from(fallbackTitle(`---- MODULE ${name} ----\n====\n`)).length).toBe(SHARE_LIMITS.MAX_TITLE_CHARS);
    expect(fallbackTitle("no module here")).toBe("Untitled spec");
    const kv = makeKv();
    const res = await handleSharePost(edgeFor(post(JSON.stringify({ spec: `---- MODULE ${name} ----\n====\n`, cfg: "" })), kv));
    expect(res.status).toBe(201);
    const { id } = (await res.json()) as ShareCreateResponse;
    const stored = JSON.parse(kv.store.get(shareKey(id)) ?? "{}") as ShareRecord;
    expect(Array.from(stored.title).length).toBe(SHARE_LIMITS.MAX_TITLE_CHARS);
  });
});

describe("GET /api/share/:id", () => {
  test("missing id -> 404", async () => {
    const res = await handleShareGet(edgeFor(new Request(`${ORIGIN}/api/share/abcdefghij`), makeKv()), "abcdefghij");
    expect(res.status).toBe(404);
    expect(await res.json()).toMatchObject({ code: "NOT_FOUND" });
  });

  test("malformed ids -> 400 and never reach KV", async () => {
    const kv = makeKv();
    for (const id of ["../x", "abcdefg", "a".repeat(17), "abc%00defgh", "abc\u0000defgh", ""]) {
      const res = await handleShareGet(edgeFor(new Request(`${ORIGIN}/api/share/x`), kv), id);
      expect(res.status).toBe(400);
    }
    expect(kv.reads).toBe(0);
  });

  test("corrupt stored record -> 500 CORRUPT_RECORD", async () => {
    const kv = makeKv();
    kv.store.set(shareKey("abcdefghij"), JSON.stringify({ id: "abcdefghij", nope: true }));
    const res = await handleShareGet(edgeFor(new Request(`${ORIGIN}/api/share/abcdefghij`), kv), "abcdefghij");
    expect(res.status).toBe(500);
    expect(await res.json()).toMatchObject({ code: "CORRUPT_RECORD" });
  });

  test("KV read failure -> 503 with a fixed message, not cached", async () => {
    const kv = makeKv();
    kv.failGet = true;
    const res = await handleShareGet(edgeFor(new Request(`${ORIGIN}/api/share/abcdefghij`), kv), "abcdefghij");
    expect(res.status).toBe(503);
    expect(res.headers.get("cache-control")).toBe("no-store");
    const body = (await res.json()) as { error: string };
    expect(body).toMatchObject({ code: "KV_UNAVAILABLE", error: "Share storage is unavailable" });
    expect(body.error).not.toContain("secret");
  });
});

// ---------------------------------------------------------------------------
// source.ts (browser side)
// ---------------------------------------------------------------------------

const RECORD: ShareRecord = {
  id: "abcdefghij",
  title: "Counter",
  spec: SPEC,
  cfg: CFG,
  flags: { deadlock: true, symbolic: false, symmetry: false },
  createdAt: "2026-12-01T00:00:00.000Z",
};

const fakeFetch = (respond: (url: string, init?: RequestInit) => Response | Promise<Response>) => {
  const calls: string[] = [];
  const impl = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    calls.push(url);
    return respond(url, init);
  }) as typeof fetch;
  return { impl, calls };
};

const jsonResponse = (status: number, body: unknown): Response =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

describe("source.ts legacy links", () => {
  test("encode/decode round-trips text and flags (incl. non-ASCII)", () => {
    const spec = { tla: "---- MODULE Ünï ----\n====", cfg: "INIT Init", flags: { deadlock: false, symbolic: true, symmetry: true } };
    expect(decodeLegacySpec(encodeLegacySpec(spec))).toEqual(spec);
  });

  test("readHashSource: none, preset, spec and bad spec", () => {
    expect(readHashSource("")).toEqual({ _tag: "None" });
    expect(readHashSource("#preset=diehard")).toEqual({ _tag: "Preset", id: "diehard" });
    const spec = { tla: "x", cfg: "", flags: { deadlock: true, symbolic: false, symmetry: false } };
    expect(readHashSource(`#spec=${encodeLegacySpec(spec)}`)).toEqual({ _tag: "Spec", spec });
    expect(readHashSource("#spec=!!!")._tag).toBe("BadSpec");
    expect(readHashSource(`#spec=${btoa(JSON.stringify({ cfg: "" })).replace(/=+$/, "")}`)._tag).toBe("BadSpec");
  });

  test("measureShare counts UTF-8 bytes and code points; shareOverLimit names the first cap", () => {
    expect(measureShare("é", "ab", "  🐯x  ")).toEqual({ specBytes: 2, cfgBytes: 2, titleChars: 2 });
    expect(shareOverLimit({ specBytes: SHARE_LIMITS.MAX_SPEC_BYTES, cfgBytes: 0, titleChars: 0 })).toBeNull();
    expect(shareOverLimit({ specBytes: SHARE_LIMITS.MAX_SPEC_BYTES + 1, cfgBytes: 0, titleChars: 0 })).toContain("spec");
    expect(shareOverLimit({ specBytes: 0, cfgBytes: SHARE_LIMITS.MAX_CFG_BYTES + 1, titleChars: 0 })).toContain("config");
    expect(shareOverLimit({ specBytes: 0, cfgBytes: 0, titleChars: SHARE_LIMITS.MAX_TITLE_CHARS + 1 })).toContain("title");
  });
});

describe("source.ts share client", () => {
  test("fetchShare: found, missing, bad id (no request), server error, bad record", async () => {
    const ok = fakeFetch(() => jsonResponse(200, RECORD));
    expect(await fetchShare(RECORD.id, ok.impl)).toEqual({ _tag: "Found", record: RECORD });
    expect(ok.calls).toEqual([`/api/share/${RECORD.id}`]);

    expect(await fetchShare(RECORD.id, fakeFetch(() => jsonResponse(404, { error: "Share not found" })).impl)).toEqual({ _tag: "Missing" });

    const never = fakeFetch(() => jsonResponse(200, RECORD));
    expect(await fetchShare("../etc", never.impl)).toEqual({ _tag: "Missing" });
    expect(never.calls).toEqual([]);

    expect(await fetchShare(RECORD.id, fakeFetch(() => jsonResponse(503, { error: "Share storage is unavailable" })).impl)).toEqual({
      _tag: "Failed",
      message: "Share storage is unavailable (HTTP 503)",
    });
    const bad = await fetchShare(RECORD.id, fakeFetch(() => jsonResponse(200, { id: RECORD.id })).impl);
    expect(bad._tag).toBe("Failed");
    const offline = await fetchShare(RECORD.id, fakeFetch(() => Promise.reject(new Error("offline"))).impl);
    expect(offline).toEqual({ _tag: "Failed", message: "Network error: offline" });
  });

  test("createShare: 201 -> Created, 413 -> Failed with the server message, malformed 201 -> Failed", async () => {
    const created = { id: RECORD.id, url: `${ORIGIN}/p/${RECORD.id}`, ogUrl: `${ORIGIN}/og/p/${RECORD.id}.png`, createdAt: RECORD.createdAt };
    const input = { title: "Counter", spec: SPEC, cfg: CFG, flags: RECORD.flags };
    expect(await createShare(input, fakeFetch(() => jsonResponse(201, created)).impl)).toEqual({ _tag: "Created", response: created });
    const tooBig = await createShare(input, fakeFetch(() => jsonResponse(413, { error: "Payload too large: spec" })).impl);
    expect(tooBig).toEqual({ _tag: "Failed", message: "Payload too large: spec (HTTP 413)" });
    const malformed = await createShare(input, fakeFetch(() => jsonResponse(201, { id: "nope" })).impl);
    expect(malformed._tag).toBe("Failed");
  });

  test("readEmbeddedShare: matching id, other id, absent element, broken payload", () => {
    const docWith = (text: string | null) =>
      ({ getElementById: (id: string) => (id === INITIAL_SHARE_ELEMENT_ID && text !== null ? { textContent: text } : null) }) as unknown as Document;
    expect(readEmbeddedShare(docWith(JSON.stringify(RECORD)), RECORD.id)).toEqual(RECORD);
    expect(readEmbeddedShare(docWith(JSON.stringify(RECORD)), "zzzzzzzzzz")).toBeNull();
    expect(readEmbeddedShare(docWith(null), RECORD.id)).toBeNull();
    expect(() => readEmbeddedShare(docWith("{nope"), RECORD.id)).toThrow();
    expect(() => readEmbeddedShare(docWith(JSON.stringify({ id: RECORD.id })), RECORD.id)).toThrow();
  });
});

describe("legacy.ts toPresetCatalog", () => {
  test("accepts docs/presets.js (the source scripts/sync-assets.ts copies to /presets.js)", async () => {
    const href = new URL("../../../../docs/presets.js", import.meta.url).href;
    const catalog = toPresetCatalog((await import(href)) as Record<string, unknown>);
    expect(catalog.presets.length).toBeGreaterThan(0);
    expect(catalog.presets.some((preset) => preset.id === catalog.defaultPresetId)).toBe(true);
    const groupIds = new Set(catalog.groups.map((group) => group.id));
    expect(catalog.presets.every((preset) => groupIds.has(preset.group))).toBe(true);
  });

  test("rejects malformed namespaces with LegacyAssetError", () => {
    const preset = { id: "a", group: "g", name: "A", note: "", deadlock: true, symbolic: false, symmetry: false, tla: "", cfg: "" };
    const good = { DEFAULT_PRESET_ID: "a", PRESET_GROUPS: [{ id: "g", label: "G" }], PRESETS: [preset] };
    expect(toPresetCatalog(good).defaultPresetId).toBe("a");
    for (const bad of [
      { ...good, PRESETS: "nope" },
      { ...good, PRESETS: [{ ...preset, tla: 1 }] },
      { ...good, PRESET_GROUPS: [{ id: "g" }] },
      { ...good, DEFAULT_PRESET_ID: "missing" },
      { ...good, PRESETS: [{ ...preset, group: "orphan" }] },
    ]) {
      expect(() => toPresetCatalog(bad)).toThrow(LegacyAssetError);
    }
  });
});
