import * as Cloudflare from "@alchemy.run/cloudflare";
import * as Alchemy from "alchemy";
import * as Effect from "effect/Effect";

export const Shares = Cloudflare.KV.Namespace("Shares");

const isDev = process.argv.includes("dev");

export default Alchemy.Stack(
  "TigerTlaSite",
  {
    providers: Cloudflare.providers(),
    state: isDev ? Alchemy.localState() : Cloudflare.state(),
  },
  Effect.gen(function* () {
    const stage = yield* Alchemy.Stage;
    const isProd = stage === "prod";
    const shares = yield* Shares;

    // `main` is a string path: Node/Bun never evaluates src/worker.ts at
    // deploy time, so the Worker can statically import .wasm / .bin modules.
    // `compatibility` is omitted on purpose (Alchemy default date, where
    // nodejs_compat is already default-on; never add it manually).
    const site = yield* Cloudflare.Website.Vite("Site", {
      main: "src/worker.ts",
      ...(isProd
        ? {
            domain: {
              name: "tiger-tla.dev",
              redirects: ["www.tiger-tla.dev"],
            },
          }
        : {}),
      env: {
        SHARES_KV: shares,
        SITE_ORIGIN: process.env.SITE_ORIGIN ?? (isProd ? "https://tiger-tla.dev" : ""),
      },
      assets: {
        // Real 404s for unknown routes (AR-READ-02): unmatched requests fall through
        // to src/worker.ts instead of returning HTTP 200 index.html silently.
        notFoundHandling: "none",
        // Static assets (/assets/*, /tiger-tla.wasm, /worker.js, /graph/*, ...)
        // bypass the Worker completely; these paths always hit src/worker.ts first.
        runWorkerFirst: [
          "/",
          "/index.md",
          "/learn",
          "/learn.md",
          "/learn/*",
          "/docs",
          "/docs.md",
          "/docs/*",
          "/playground",
          "/playground.md",
          "/playground/*",
          "/p/*",
          "/api/*",
          "/og/*",
          "/llms.txt",
          "/llms-full.txt",
          "/skill.md",
          "/.well-known/*",
          "/robots.txt",
          "/sitemap.xml",
        ],
      },
      memo: {
        include: ["src/**", "public/**", "index.html", "package.json", "vite.config.ts"],
        // An explicit `exclude` replaces the .gitignore filter. Without it the
        // synced (gitignored) public/ files — tiger-tla.wasm, editor.bundle.js,
        // presets.js — would be dropped from the memo hash and a new wasm
        // would never trigger a rebuild/redeploy.
        exclude: ["**/.DS_Store"],
        lockfile: true,
      },
    });

    return {
      url: site.url,
    };
  }),
);
