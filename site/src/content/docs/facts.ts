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
   * bench/PROGRESSION.md, run 16 `waves25-28` (2026-12-09T11:30:46Z), raw
   * artifact bench/runs/2026-12-09_113046_waves25-28.json. CPU-only numbers,
   * same as README.md and docs/stats.json.
   */
  bench: {
    host: "8-vCPU AMD EPYC Linux VM, 16 GB RAM",
    method: "median of 3 runs, 8 workers, identical configs",
    quickSuite: "70.3 ms",
    quickSuiteRam: "17.1 MB",
    suite2: "4.23 s",
    suite2Ms: "4,231.6 ms",
    suite2Ram: "227 MB",
    geomeanVsTlc: "24.3×",
    warpspecWarm: "4.12 s",
    warpspecWarmRam: "374 MB",
    warpspecCold: "35.9 s",
  },
} as const;
