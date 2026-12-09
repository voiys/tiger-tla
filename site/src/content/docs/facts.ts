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
   * bench/PROGRESSION.md, run `v0.9.0-wave23` (2026-12-08T10:54:56Z), raw
   * artifact bench/runs/2026-12-08_105456_v0.9.0-wave23.json. Same numbers as
   * README.md and docs/stats.json.
   */
  bench: {
    host: "8-vCPU AMD EPYC Linux VM, 16 GB RAM",
    method: "median of 3 runs, 8 workers, identical configs",
    quickSuite: "85.7 ms",
    quickSuiteRam: "16.1 MB",
    suite2: "4.49 s",
    suite2Ms: "4,485.2 ms",
    suite2Ram: "227 MB",
    geomeanVsTlc: "27.3×",
    warpspecWarm: "4.15 s",
    warpspecWarmRam: "349 MB",
    warpspecCold: "61.9 s",
    /** Commit c26b466 subject: "Wave 24 x86_64 perf (-18.3% Suite 2) and ARM64 Native JIT Round 2 (2.01x M4 Max)". */
    wave24Suite2Delta: "-18.3%",
    /** 4,485.2 ms x (1 - 0.183) = 3,664 ms. Derived, not a recorded run. */
    wave24Suite2: "3.66 s",
    wave24M4Max: "2.01×",
  },
} as const;
