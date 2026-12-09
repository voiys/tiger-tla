/**
 * Share API + KV persistence (P-05). Pure Workers TypeScript: no DOM, no Node.
 *
 *   POST /api/share      -> handleSharePost  (201 | 400 | 413 | 409 | 503)
 *   GET  /api/share/:id  -> handleShareGet   (200 | 400 | 404 | 500 | 503)
 *   getShareRecord(env, id) for the Edge SEO module (`/p/:id`, `/og/p/:id.png`).
 *
 * Limits are enforced on bytes BEFORE schema decode (DESIGN_SPEC §1.4 rule 3):
 * a `Content-Length` pre-check, then a streaming read that stops as soon as the
 * body passes `MAX_RAW_BODY_BYTES` (so a lying or absent `Content-Length`
 * never gets a huge body buffered), then per-field UTF-8 byte checks on the
 * parsed JSON, and only then `ShareCreateInputSchema`.
 *
 * IDs are content-addressed: the first 10 base64url chars of SHA-256 over a
 * canonical encoding of the record's content, so the same input always maps
 * to the same `/p/:id` and the GET answer can be cached as immutable.
 */
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";

import {
  SHARE_LIMITS,
  ShareCreateInputSchema,
  ShareRecordSchema,
  type GetShareRecord,
  type HandleShareGet,
  type HandleSharePost,
  type ShareCreateResponse,
  type ShareFlags,
  type ShareRecord,
} from "../contracts.ts";

export type ShareErrorCode =
  | "PAYLOAD_TOO_LARGE"
  | "INVALID_JSON"
  | "INVALID_BODY"
  | "EMPTY_SPEC"
  | "INVALID_ID"
  | "NOT_FOUND"
  | "ID_COLLISION"
  | "CORRUPT_RECORD"
  | "KV_UNAVAILABLE";

export interface ShareErrorPayload {
  readonly error: string;
  readonly code: ShareErrorCode;
  readonly field?: string;
  readonly limits?: typeof PUBLIC_LIMITS;
}

/** Byte/char caps echoed in every 413 so clients can show them. */
const PUBLIC_LIMITS = {
  bodyBytes: SHARE_LIMITS.MAX_RAW_BODY_BYTES,
  specBytes: SHARE_LIMITS.MAX_SPEC_BYTES,
  cfgBytes: SHARE_LIMITS.MAX_CFG_BYTES,
  titleChars: SHARE_LIMITS.MAX_TITLE_CHARS,
} as const;

export const SHARE_ID_LENGTH = 10;
const PRESET_ID_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;
const DEFAULT_FLAGS: ShareFlags = { deadlock: true, symbolic: false, symmetry: false };

const json = (status: number, body: unknown, headers: Readonly<Record<string, string>> = {}): Response =>
  new Response(JSON.stringify(body), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "x-content-type-options": "nosniff",
      "cache-control": "no-store",
      ...headers,
    },
  });

const fail = (status: number, payload: ShareErrorPayload): Response => json(status, payload);

const tooLarge = (field: string, detail: string): Response =>
  fail(413, { error: `Payload too large: ${detail}`, code: "PAYLOAD_TOO_LARGE", field, limits: PUBLIC_LIMITS });

const utf8 = new TextEncoder();
const byteLength = (text: string): number => utf8.encode(text).byteLength;
/** Characters as the user sees them (code points), so an emoji counts once. */
const charLength = (text: string): number => {
  let count = 0;
  for (const _ of text) count += 1;
  return count;
};

const decodeShareRecord = Schema.decodeUnknownSync(ShareRecordSchema);
const decodeShareInput = Schema.decodeUnknownResult(ShareCreateInputSchema);

export const shareKey = (id: string): string => `share:${id}`;

export const isShareId = (id: string): boolean => SHARE_LIMITS.ID_PATTERN.test(id);

// ---------------------------------------------------------------------------
// Body reading
// ---------------------------------------------------------------------------

type BodyRead =
  | { readonly _tag: "Ok"; readonly bytes: Uint8Array }
  | { readonly _tag: "TooLarge" }
  | { readonly _tag: "Failed"; readonly message: string };

/**
 * Reads at most `limit` bytes. Stops and cancels the stream the moment the
 * running total passes `limit`, whatever `Content-Length` claimed.
 */
export const readBodyCapped = async (request: Request, limit: number): Promise<BodyRead> => {
  const declared = request.headers.get("content-length");
  if (declared !== null) {
    const length = Number(declared);
    if (Number.isFinite(length) && length > limit) return { _tag: "TooLarge" };
  }
  const body = request.body;
  if (body === null) return { _tag: "Ok", bytes: new Uint8Array(0) };
  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > limit) {
        await reader.cancel("share body over limit").catch(() => undefined);
        return { _tag: "TooLarge" };
      }
      chunks.push(value);
    }
  } catch (error) {
    return { _tag: "Failed", message: error instanceof Error ? error.message : String(error) };
  } finally {
    reader.releaseLock();
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return { _tag: "Ok", bytes };
};

// ---------------------------------------------------------------------------
// IDs + record building
// ---------------------------------------------------------------------------

const toBase64Url = (bytes: Uint8Array): string => {
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
};

/** Canonical content string: field order fixed, so key order in the request never matters. */
const canonicalContent = (content: Omit<ShareRecord, "id" | "createdAt">): string =>
  JSON.stringify([
    "tiger-tla.share/1",
    content.title,
    content.spec,
    content.cfg,
    content.flags.deadlock,
    content.flags.symbolic,
    content.flags.symmetry,
    content.presetId ?? null,
  ]);

export const shareIdFor = async (content: Omit<ShareRecord, "id" | "createdAt">): Promise<string> => {
  const digest = await crypto.subtle.digest("SHA-256", utf8.encode(canonicalContent(content)));
  return toBase64Url(new Uint8Array(digest).slice(0, 9)).slice(0, SHARE_ID_LENGTH);
};

const sameContent = (a: ShareRecord, b: Omit<ShareRecord, "id" | "createdAt">): boolean =>
  canonicalContent(a) === canonicalContent(b);

/** Titles are one line: control chars and runs of whitespace collapse to one space. */
const cleanTitle = (title: string): string =>
  title.replace(/[\p{Cc}\p{Zl}\p{Zp}]+/gu, " ").replace(/\s+/g, " ").trim();

/** First `max` code points (an emoji counts once, matching `charLength`). */
const clampChars = (text: string, max: number): string => Array.from(text).slice(0, max).join("");

/** The MODULE name, clamped so a long identifier can never store an over-cap title. */
export const fallbackTitle = (spec: string): string => {
  const module = /-{4,}\s*MODULE\s+([A-Za-z_][A-Za-z0-9_]*)/.exec(spec);
  return clampChars(module?.[1] ?? "Untitled spec", SHARE_LIMITS.MAX_TITLE_CHARS);
};

// ---------------------------------------------------------------------------
// KV access
// ---------------------------------------------------------------------------

class KvError extends Error {}
class CorruptRecordError extends Error {}

const readRecord = async (env: Parameters<GetShareRecord>[0], id: string): Promise<ShareRecord | null> => {
  let raw: unknown;
  try {
    raw = await env.SHARES_KV.get(shareKey(id), "json");
  } catch (error) {
    // A malformed JSON value also lands here (KV's json parse); both are server faults.
    if (error instanceof SyntaxError) {
      throw new CorruptRecordError(`SHARES_KV ${shareKey(id)} is not valid JSON`, { cause: error });
    }
    throw new KvError(`SHARES_KV get ${shareKey(id)} failed`, { cause: error });
  }
  if (raw === null) return null;
  try {
    return decodeShareRecord(raw);
  } catch (error) {
    throw new CorruptRecordError(`SHARES_KV ${shareKey(id)} does not match ShareRecordSchema`, { cause: error });
  }
};

export const getShareRecord: GetShareRecord = async (env, id) => {
  if (!isShareId(id)) return null;
  return readRecord(env, id);
};

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

export const handleSharePost: HandleSharePost = async (edge) => {
  const body = await readBodyCapped(edge.request, SHARE_LIMITS.MAX_RAW_BODY_BYTES);
  if (body._tag === "TooLarge") {
    return tooLarge("body", `request body exceeds ${SHARE_LIMITS.MAX_RAW_BODY_BYTES} bytes`);
  }
  if (body._tag === "Failed") {
    return fail(400, { error: `Could not read the request body: ${body.message}`, code: "INVALID_BODY" });
  }

  let text: string;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(body.bytes);
  } catch {
    return fail(400, { error: "Request body is not valid UTF-8", code: "INVALID_JSON" });
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    return fail(400, {
      error: `Request body is not valid JSON: ${error instanceof Error ? error.message : String(error)}`,
      code: "INVALID_JSON",
    });
  }

  // Byte caps on the raw fields first, so an oversized spec is a 413 even if
  // some other field would also fail the schema.
  if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
    const fields = parsed as Record<string, unknown>;
    if (typeof fields.spec === "string" && byteLength(fields.spec) > SHARE_LIMITS.MAX_SPEC_BYTES) {
      return tooLarge("spec", `spec exceeds ${SHARE_LIMITS.MAX_SPEC_BYTES} UTF-8 bytes`);
    }
    if (typeof fields.cfg === "string" && byteLength(fields.cfg) > SHARE_LIMITS.MAX_CFG_BYTES) {
      return tooLarge("cfg", `cfg exceeds ${SHARE_LIMITS.MAX_CFG_BYTES} UTF-8 bytes`);
    }
    if (typeof fields.title === "string" && charLength(fields.title) > SHARE_LIMITS.MAX_TITLE_CHARS) {
      return tooLarge("title", `title exceeds ${SHARE_LIMITS.MAX_TITLE_CHARS} characters`);
    }
  }

  const decoded = decodeShareInput(parsed);
  if (Result.isFailure(decoded)) {
    return fail(400, { error: `Request body does not match ShareCreateInput: ${decoded.failure.message}`, code: "INVALID_BODY" });
  }
  const input = decoded.success;
  if (input.spec.trim() === "") return fail(400, { error: "spec must not be empty", code: "EMPTY_SPEC", field: "spec" });
  if (input.presetId !== undefined && !PRESET_ID_PATTERN.test(input.presetId)) {
    return fail(400, { error: "presetId must match ^[A-Za-z0-9_-]{1,64}$", code: "INVALID_BODY", field: "presetId" });
  }

  const title = cleanTitle(input.title ?? "");
  const content: Omit<ShareRecord, "id" | "createdAt"> = {
    title: title === "" ? fallbackTitle(input.spec) : title,
    spec: input.spec,
    cfg: input.cfg,
    flags: input.flags ?? DEFAULT_FLAGS,
    ...(input.presetId === undefined ? {} : { presetId: input.presetId }),
  };
  const id = await shareIdFor(content);

  let record: ShareRecord;
  try {
    const existing = await readRecord(edge.env, id);
    if (existing !== null) {
      if (!sameContent(existing, content)) {
        return fail(409, { error: `Share id ${id} already holds different content`, code: "ID_COLLISION" });
      }
      record = existing;
    } else {
      record = { id, ...content, createdAt: new Date().toISOString() };
      await edge.env.SHARES_KV.put(shareKey(id), JSON.stringify(record));
    }
  } catch (error) {
    // Full detail goes to the log; the client only gets a fixed message.
    console.error("[tiger-tla] share create failed:", error);
    if (error instanceof CorruptRecordError) {
      return fail(500, { error: error.message, code: "CORRUPT_RECORD" });
    }
    return fail(503, { error: "Share storage is unavailable", code: "KV_UNAVAILABLE" });
  }

  const url = `${edge.origin}/p/${id}`;
  const response: ShareCreateResponse = {
    id,
    url,
    ogUrl: `${edge.origin}/og/p/${id}.png`,
    createdAt: record.createdAt,
  };
  return json(201, response, { location: url });
};

export const handleShareGet: HandleShareGet = async (edge, id) => {
  if (!isShareId(id)) return fail(400, { error: "Invalid share id", code: "INVALID_ID" });
  let record: ShareRecord | null;
  try {
    record = await readRecord(edge.env, id);
  } catch (error) {
    console.error("[tiger-tla] share read failed:", error);
    if (error instanceof CorruptRecordError) return fail(500, { error: error.message, code: "CORRUPT_RECORD" });
    return fail(503, { error: "Share storage is unavailable", code: "KV_UNAVAILABLE" });
  }
  if (record === null) return fail(404, { error: "Share not found", code: "NOT_FOUND" });
  return json(200, record, { "cache-control": "public, max-age=31536000, immutable" });
};
