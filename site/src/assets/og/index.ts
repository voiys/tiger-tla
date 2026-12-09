/**
 * Static State-Space Mark assets bundled inside the Edge Worker for OG cards.
 * Uses `*.bin` so Cloudflare/Alchemy treats them as Data (`ArrayBuffer`) with
 * zero runtime network fetches.
 */
import iconBin from "./state-space-icon.png.bin";
import markBin from "./state-space-mark.jpg.bin";

const CHUNK_SIZE = 8192;
const FALLBACK_PNG_URI =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
const FALLBACK_JPEG_URI =
  "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA=";

const toBytes = (input: unknown): Uint8Array | null => {
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  return null;
};

const toDataUri = (input: unknown, mime: "image/jpeg" | "image/png"): string => {
  const bytes = toBytes(input);
  if (bytes === null || bytes.byteLength === 0) {
    return mime === "image/jpeg" ? FALLBACK_JPEG_URI : FALLBACK_PNG_URI;
  }
  const chunks: Array<string> = [];
  for (let i = 0; i < bytes.byteLength; i += CHUNK_SIZE) {
    const slice = bytes.subarray(i, Math.min(i + CHUNK_SIZE, bytes.byteLength));
    chunks.push(String.fromCharCode(...slice));
  }
  return `data:${mime};base64,${btoa(chunks.join(""))}`;
};

export const STATE_SPACE_MARK_URI: string = toDataUri(markBin, "image/jpeg");
export const STATE_SPACE_ICON_URI: string = toDataUri(iconBin, "image/png");
