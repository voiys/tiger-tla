/**
 * The 54 playground presets, read at the Edge from the synced `/presets.js`
 * static asset (copied verbatim from docs/presets.js by scripts/sync-assets.ts)
 * so the playground HTML fallback and /playground.md can never drift from the
 * real preset list. `PRESET_GROUPS` and `PRESETS` in that file are JSON array
 * literals, so they are sliced out and parsed with JSON.parse (no eval).
 *
 * A missing or malformed asset is a deployment bug: it throws (the Worker
 * logs it and answers 500) instead of quietly serving a page without presets.
 */
import type { WorkerEnv } from "../../contracts.ts";

export interface PresetSummary {
  readonly id: string;
  readonly group: string;
  readonly name: string;
  readonly note: string;
  readonly deadlock: boolean;
  readonly symbolic: boolean;
  readonly symmetry: boolean;
}

export interface PresetGroup {
  readonly id: string;
  readonly label: string;
}

export interface PresetCatalog {
  readonly groups: ReadonlyArray<PresetGroup>;
  readonly presets: ReadonlyArray<PresetSummary>;
}

const sliceArrayLiteral = (source: string, name: string): unknown => {
  const declaration = `export const ${name} = `;
  const start = source.indexOf(declaration);
  if (start === -1) throw new Error(`/presets.js has no \`${declaration}\``);
  const from = source.indexOf("[", start + declaration.length);
  if (from === -1) throw new Error(`/presets.js: cannot find the start of ${name}`);
  // The closing `];` sits on its own line; tolerate CRLF checkouts.
  const close = /\r?\n\];/.exec(source.slice(from));
  if (close === null) throw new Error(`/presets.js: cannot find the end of ${name}`);
  const end = from + close.index + close[0].length - 1; // index of the `;`
  return JSON.parse(source.slice(from, end));
};

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

const str = (record: Record<string, unknown>, key: string, where: string): string => {
  const value = record[key];
  if (typeof value !== "string") throw new Error(`/presets.js: ${where}.${key} is not a string`);
  return value;
};

export const parsePresetCatalog = (source: string): PresetCatalog => {
  const rawGroups = sliceArrayLiteral(source, "PRESET_GROUPS");
  const rawPresets = sliceArrayLiteral(source, "PRESETS");
  if (!Array.isArray(rawGroups) || !Array.isArray(rawPresets)) throw new Error("/presets.js: PRESET_GROUPS / PRESETS are not arrays");
  const groups = rawGroups.map((entry, index): PresetGroup => {
    if (!isRecord(entry)) throw new Error(`/presets.js: PRESET_GROUPS[${index}] is not an object`);
    return { id: str(entry, "id", `PRESET_GROUPS[${index}]`), label: str(entry, "label", `PRESET_GROUPS[${index}]`) };
  });
  const presets = rawPresets.map((entry, index): PresetSummary => {
    if (!isRecord(entry)) throw new Error(`/presets.js: PRESETS[${index}] is not an object`);
    const where = `PRESETS[${index}]`;
    return {
      id: str(entry, "id", where),
      group: str(entry, "group", where),
      name: str(entry, "name", where),
      note: str(entry, "note", where),
      deadlock: entry["deadlock"] === true,
      symbolic: entry["symbolic"] === true,
      symmetry: entry["symmetry"] === true,
    };
  });
  return { groups, presets };
};

/**
 * Plain data only. workerd forbids sharing I/O objects (a Promise wrapping
 * `env.ASSETS.fetch`, a Response, a stream) across requests, so the module
 * scope caches the parsed catalog after it resolves, never the in-flight fetch.
 * Concurrent cold requests may each fetch once; that is harmless.
 */
let cached: PresetCatalog | null = null;

/** Loads (once per isolate, after the first success) the preset catalog from the `/presets.js` asset. */
export const loadPresetCatalog = async (env: WorkerEnv, requestUrl: string): Promise<PresetCatalog> => {
  if (cached !== null) return cached;
  const response = await env.ASSETS.fetch(new Request(new URL("/presets.js", requestUrl), { method: "GET" }));
  if (!response.ok) throw new Error(`/presets.js from ASSETS returned HTTP ${response.status}`);
  const catalog = parsePresetCatalog(await response.text());
  cached = catalog;
  return catalog;
};
