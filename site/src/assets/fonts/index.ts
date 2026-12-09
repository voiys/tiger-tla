/**
 * Static OG card fonts for `@cf-wasm/og/workerd` (owned by P-01, consumed by
 * P-06 `src/server/og.ts`). See README.md for provenance, subsets and glyph
 * coverage.
 *
 * Every `*.ttf.bin` import is an `ArrayBuffer` at runtime: alchemy's Vite
 * Worker build applies workerd's default module rules (`*.bin` -> Data), so the
 * fonts ship inside the Worker bundle. No network fetch, no package.json or
 * alchemy.run.ts change. Import this module from Edge code only (never from
 * the client bundle).
 */
import type { Font } from "@cf-wasm/og/workerd";

import interBold from "./inter-latin-700.ttf.bin";
import interRegular from "./inter-latin-400.ttf.bin";
import jetBrainsMonoBold from "./jetbrains-mono-latin-700.ttf.bin";
import jetBrainsMonoRegular from "./jetbrains-mono-latin-400.ttf.bin";

/** CSS `fontFamily` names to use in Satori element styles. */
export const OG_FONT_FAMILY = {
  /** Display and body text (Inter 400, 700). */
  sans: "Inter",
  /** TLA+ code previews (JetBrains Mono 400, 700). */
  mono: "JetBrains Mono",
} as const;

/** Pass as `fonts: [...OG_FONTS]` to `ImageResponse.async(element, { width: 1200, height: 630, fonts })`. */
export const OG_FONTS: ReadonlyArray<Font> = [
  { name: OG_FONT_FAMILY.sans, data: interRegular, weight: 400, style: "normal" },
  { name: OG_FONT_FAMILY.sans, data: interBold, weight: 700, style: "normal" },
  { name: OG_FONT_FAMILY.mono, data: jetBrainsMonoRegular, weight: 400, style: "normal" },
  { name: OG_FONT_FAMILY.mono, data: jetBrainsMonoBold, weight: 700, style: "normal" },
];
