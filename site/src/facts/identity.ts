/**
 * The site's identity: the facts every page's shell carries (the footer's links and version line, the
 * header's GitHub link). Part of src/facts.ts, which re-exports them and builds FACTS from them; apart
 * so the shell's chunk does not carry every channel, benchmark and claim (src/facts.ts makes calls at
 * load, so a bundler cannot drop what the shell does not read). test/facts.test.ts treats this file as
 * src/facts.ts.
 */

/** `pub const version` in ../src/main.zig:15 and `.version` in ../build.zig.zon:3 (checked 2026-12-15). */
export const VERSION = "0.17.0";
/** github.com/voiys/tiger-tla (`gh api repos/voiys/tiger-tla`, checked 2026-12-15). */
export const REPO_SLUG = "voiys/tiger-tla";
export const REPO_URL = `https://github.com/${REPO_SLUG}`;
export const RELEASES_URL = `${REPO_URL}/releases`;
/** ../LICENSE:1-2 (`MIT + No Capture License (MITNC-1.1)`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`). */
export const LICENSE = "MITNC-1.1";
/** TLA+ Arena site root (footer: "Built on 2026-12-14 from f9a893e by workflow run 49196705092"; fetched 2026-12-15). */
export const ARENA_ROOT = "https://tlaplus-arena.julin.ai";
export const ARENA_URL = `${ARENA_ROOT}/checkers/ttla/index.html`;
/** TLA+ Foundation FuzzTLA repo (`gh api repos/tlaplus/model-checker-hardening`, checked 2026-12-15). */
export const FUZZTLA_REPO = "https://github.com/tlaplus/model-checker-hardening";
export const FUZZTLA_FINDINGS_URL = `${FUZZTLA_REPO}/tree/main/findings/ttla`;

export const SITE_VERSION = VERSION;
export const GITHUB_REPO_URL = REPO_URL;
