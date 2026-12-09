/**
 * Where the playground's spec comes from, plus the browser side of the Share
 * API. DOM-light and side-effect free apart from `fetch`, so it is unit tested.
 *
 * - Legacy hash links from the docs/ workbench: `#preset=<id>` and
 *   `#spec=<base64url JSON { tla, cfg, d, s, y }>` (docs/shell.js
 *   encodeShareState/decodeShareState) still decode.
 * - `/p/:id` hydrates from the Edge-injected
 *   `<script type="application/json" id="tiger-initial-share">` when its id
 *   matches, and only otherwise from `GET /api/share/:id`.
 */
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";

import {
  SHARE_LIMITS,
  ShareRecordSchema,
  type ShareCreateInput,
  type ShareCreateResponse,
  type ShareFlags,
  type ShareRecord,
} from "../../contracts.ts";

export interface SpecSource {
  readonly tla: string;
  readonly cfg: string;
  readonly flags: ShareFlags;
}

// ---------------------------------------------------------------------------
// Legacy hash links
// ---------------------------------------------------------------------------

export type HashSource =
  | { readonly _tag: "None" }
  | { readonly _tag: "Preset"; readonly id: string }
  | { readonly _tag: "Spec"; readonly spec: SpecSource }
  | { readonly _tag: "BadSpec"; readonly reason: string };

const fromBase64Url = (encoded: string): Uint8Array => {
  if (!/^[A-Za-z0-9_-]*$/.test(encoded)) throw new Error("not base64url");
  const binary = atob(encoded.replace(/-/g, "+").replace(/_/g, "/"));
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
};

/** Mirrors docs/shell.js `decodeShareState` (d !== 0 means deadlock on). */
export const decodeLegacySpec = (encoded: string): SpecSource => {
  const data: unknown = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(fromBase64Url(encoded)));
  if (typeof data !== "object" || data === null || Array.isArray(data)) throw new Error("not a spec object");
  const fields = data as Record<string, unknown>;
  if (typeof fields.tla !== "string") throw new Error("the link has no spec text");
  return {
    tla: fields.tla,
    cfg: typeof fields.cfg === "string" ? fields.cfg : "",
    flags: { deadlock: fields.d !== 0, symbolic: fields.s === 1, symmetry: fields.y === 1 },
  };
};

/** Same encoding docs/shell.js produced, so old and new links round-trip. */
export const encodeLegacySpec = (spec: SpecSource): string => {
  const payload = JSON.stringify({
    tla: spec.tla,
    cfg: spec.cfg,
    d: spec.flags.deadlock ? 1 : 0,
    s: spec.flags.symbolic ? 1 : 0,
    y: spec.flags.symmetry ? 1 : 0,
  });
  let binary = "";
  for (const byte of new TextEncoder().encode(payload)) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
};

export const readHashSource = (hash: string): HashSource => {
  const params = new URLSearchParams(hash.startsWith("#") ? hash.slice(1) : hash);
  const preset = params.get("preset");
  if (preset !== null && preset !== "") return { _tag: "Preset", id: preset };
  const spec = params.get("spec");
  if (spec === null) return { _tag: "None" };
  try {
    return { _tag: "Spec", spec: decodeLegacySpec(spec) };
  } catch (error) {
    return { _tag: "BadSpec", reason: error instanceof Error ? error.message : String(error) };
  }
};

// ---------------------------------------------------------------------------
// Sizes vs share caps
// ---------------------------------------------------------------------------

const encoder = new TextEncoder();

export interface ShareSizes {
  readonly specBytes: number;
  readonly cfgBytes: number;
  readonly titleChars: number;
}

export const measureShare = (spec: string, cfg: string, title: string): ShareSizes => {
  let titleChars = 0;
  for (const _ of title.trim()) titleChars += 1;
  return { specBytes: encoder.encode(spec).byteLength, cfgBytes: encoder.encode(cfg).byteLength, titleChars };
};

/** First cap the sizes break, or null when the share fits. */
export const shareOverLimit = (sizes: ShareSizes): string | null => {
  if (sizes.specBytes > SHARE_LIMITS.MAX_SPEC_BYTES) return "The spec is over the 64 KiB share limit.";
  if (sizes.cfgBytes > SHARE_LIMITS.MAX_CFG_BYTES) return "The config is over the 16 KiB share limit.";
  if (sizes.titleChars > SHARE_LIMITS.MAX_TITLE_CHARS) return `The title is over ${SHARE_LIMITS.MAX_TITLE_CHARS} characters.`;
  return null;
};

// ---------------------------------------------------------------------------
// Share API client
// ---------------------------------------------------------------------------

const decodeRecord = Schema.decodeUnknownResult(ShareRecordSchema);

export const INITIAL_SHARE_ELEMENT_ID = "tiger-initial-share";

/**
 * The record the Edge embedded for a cold `/p/:id` load, if it is for `id`.
 * A present-but-broken payload throws (a server bug must not look like a 404).
 */
export const readEmbeddedShare = (doc: Document, id: string): ShareRecord | null => {
  const element = doc.getElementById(INITIAL_SHARE_ELEMENT_ID);
  if (element === null) return null;
  const text = element.textContent ?? "";
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (error) {
    throw new Error(`#${INITIAL_SHARE_ELEMENT_ID} is not valid JSON`, { cause: error });
  }
  const decoded = decodeRecord(raw);
  if (Result.isFailure(decoded)) {
    throw new Error(`#${INITIAL_SHARE_ELEMENT_ID} does not match ShareRecordSchema: ${decoded.failure.message}`);
  }
  return decoded.success.id === id ? decoded.success : null;
};

export type ShareFetch =
  | { readonly _tag: "Found"; readonly record: ShareRecord }
  | { readonly _tag: "Missing" }
  | { readonly _tag: "Failed"; readonly message: string };

const errorMessageOf = async (response: Response): Promise<string> => {
  try {
    const body: unknown = await response.json();
    if (typeof body === "object" && body !== null && typeof (body as { error?: unknown }).error === "string") {
      return `${(body as { error: string }).error} (HTTP ${response.status})`;
    }
  } catch {
    // Not JSON: fall through to the status line.
  }
  return `HTTP ${response.status} ${response.statusText}`.trim();
};

export const fetchShare = async (id: string, fetchImpl: typeof fetch = fetch): Promise<ShareFetch> => {
  if (!SHARE_LIMITS.ID_PATTERN.test(id)) return { _tag: "Missing" };
  let response: Response;
  try {
    response = await fetchImpl(`/api/share/${encodeURIComponent(id)}`, { headers: { accept: "application/json" } });
  } catch (error) {
    return { _tag: "Failed", message: `Network error: ${error instanceof Error ? error.message : String(error)}` };
  }
  if (response.status === 404) return { _tag: "Missing" };
  if (!response.ok) return { _tag: "Failed", message: await errorMessageOf(response) };
  let raw: unknown;
  try {
    raw = await response.json();
  } catch {
    return { _tag: "Failed", message: "The share API answered with invalid JSON." };
  }
  const decoded = decodeRecord(raw);
  if (Result.isFailure(decoded)) return { _tag: "Failed", message: `Unexpected share record: ${decoded.failure.message}` };
  return { _tag: "Found", record: decoded.success };
};

export type ShareCreate =
  | { readonly _tag: "Created"; readonly response: ShareCreateResponse }
  | { readonly _tag: "Failed"; readonly message: string };

const isCreateResponse = (value: unknown): value is ShareCreateResponse => {
  if (typeof value !== "object" || value === null) return false;
  const fields = value as Record<string, unknown>;
  return (
    typeof fields.id === "string" &&
    SHARE_LIMITS.ID_PATTERN.test(fields.id) &&
    typeof fields.url === "string" &&
    typeof fields.ogUrl === "string" &&
    typeof fields.createdAt === "string"
  );
};

export const createShare = async (input: ShareCreateInput, fetchImpl: typeof fetch = fetch): Promise<ShareCreate> => {
  let response: Response;
  try {
    response = await fetchImpl("/api/share", {
      method: "POST",
      headers: { "content-type": "application/json", accept: "application/json" },
      body: JSON.stringify(input),
    });
  } catch (error) {
    return { _tag: "Failed", message: `Network error: ${error instanceof Error ? error.message : String(error)}` };
  }
  if (response.status !== 201) return { _tag: "Failed", message: await errorMessageOf(response) };
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    return { _tag: "Failed", message: "The share API answered with invalid JSON." };
  }
  if (!isCreateResponse(body)) return { _tag: "Failed", message: "The share API answered without { id, url, ogUrl, createdAt }." };
  return { _tag: "Created", response: body };
};
