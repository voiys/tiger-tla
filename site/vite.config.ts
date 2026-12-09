import { foldkit } from "@foldkit/vite-plugin";
import { defineConfig } from "vite";

// Do NOT add @cloudflare/vite-plugin here — Alchemy injects
// @alchemy.run/cloudflare-runtime/vite automatically during alchemy dev/deploy.
export default defineConfig({
  plugins: [foldkit()],
  publicDir: "public",
  build: {
    target: "esnext",
    sourcemap: false,
  },
  optimizeDeps: {
    entries: ["src/entry.ts"],
  },
});
