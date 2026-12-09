/**
 * Client entry (owned by P-01). Starts fetching the current page's chunk in
 * parallel with booting the root Foldkit application from src/router.ts.
 * The Foldkit boot replaces <div id="root"> (and the Edge's semantic fallback
 * inside it) with the shell.
 */
import * as Effect from "effect/Effect";
import { Runtime } from "foldkit";

import { makeSiteApplication, preloadPageFor, readBootFlags } from "./router.ts";

const container = document.getElementById("root");
if (container === null) {
  throw new Error('[tiger-tla] index.html is missing <div id="root">; the site cannot boot');
}

preloadPageFor(window.location.pathname, window.location.search);

Runtime.run(makeSiteApplication(container), { flags: Effect.sync(readBootFlags) });
