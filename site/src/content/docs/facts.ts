/**
 * Facts that more than one article states. Each value is copied from the
 * source named beside it, so articles interpolate instead of retyping numbers.
 */
import { GITHUB_REPO_URL, SITE_VERSION } from "../../contracts.ts";

export const FACTS = {
  /** `pub const version` in src/main.zig. */
  version: SITE_VERSION,
  release: `v${SITE_VERSION}`,
  /** mise.toml / README "Build from Source". */
  zig: "0.16.0",
  license: "MIT",
  repo: GITHUB_REPO_URL,
  releases: `${GITHUB_REPO_URL}/releases/latest`,
  /** README "Install". */
  install: {
    unix: "curl -fsSL https://raw.githubusercontent.com/voiys/tiger-tla/main/install.sh | sh",
    windows: "irm https://raw.githubusercontent.com/voiys/tiger-tla/main/install.ps1 | iex",
    nix: "nix run github:voiys/tiger-tla -- -workers auto Spec.tla",
    mise: "mise use github:voiys/tiger-tla",
    action: `voiys/tiger-tla@v${SITE_VERSION}`,
  },
  /**
   * bench/PROGRESSION.md, run 17 `w29-full-gates-aot` (2026-12-09T20:20:04Z), raw
   * artifact bench/runs/2026-12-09_202004_w29-full-gates-aot.json. CPU-only numbers,
   * same as README.md and docs/stats.json.
   */
  bench: {
    host: "8-vCPU AMD EPYC Linux VM, 16 GB RAM",
    method: "median of 3 runs, 8 workers, identical configs",
    quickSuite: "51.2 ms",
    quickSuiteRam: "17.2 MB",
    suite2: "3.46 s",
    suite2Ms: "3,463.7 ms",
    suite2Ram: "227 MB",
    geomeanVsTlc: "27.5×",
    warpspecWarm: "2.83 s",
    warpspecWarmRam: "328 MB",
    warpspecCold: "57.9 s",
  },
} as const;
