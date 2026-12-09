/**
 * Benchmark band data. The `tiger-tla` row is read live from `/stats.json`
 * (DS §1.6, ticket review item 5); a failed fetch shows an error, never stale
 * numbers. Rival rows are the verified Suite 2 medians from
 * `bench/PROGRESSION.md` (run 16, `waves25-28`, `tlaplus/Examples`, 12 models,
 * 8 workers, same 8-vCPU AMD EPYC VM, all 12/12 exact). CPU-only benchmark.
 *
 * Ranks are computed from the numbers, never hardcoded: a badge only says
 * "#1" when the row actually is first.
 */
import * as Schema from "effect/Schema";

export const StatsSchema = Schema.Struct({
  release: Schema.String,
  speedup_vs_tlc: Schema.String,
  quick_suite: Schema.String,
  suite2_total: Schema.String,
  peak_ram: Schema.String,
});
export type Stats = typeof StatsSchema.Type;

export interface BenchRow {
  readonly name: string;
  readonly seconds: number;
  readonly megabytes: number;
  /** Warm-cache rows need a separate cold compile; they are ranked apart for "instant start". */
  readonly warmCache: boolean;
  readonly note?: string;
  readonly isTiger: boolean;
}

export const RIVAL_ROWS: ReadonlyArray<BenchRow> = [
  { name: "tlx-head", seconds: 7.3635, megabytes: 670.5, warmCache: false, isTiger: false },
  { name: "tla-next", seconds: 19.7384, megabytes: 988.1, warmCache: false, isTiger: false },
  { name: "manyan", seconds: 30.0881, megabytes: 632.0, warmCache: false, isTiger: false },
  { name: "everystate", seconds: 30.8838, megabytes: 1350.4, warmCache: false, isTiger: false },
  { name: "fasttlc", seconds: 35.3455, megabytes: 1881.4, warmCache: false, isTiger: false },
];

export const BENCH_SOURCE =
  "Bucket 1B (Immediate CPU) · tlaplus/Examples · 12 models · 8 workers · median of 3 · 8-vCPU AMD EPYC VM · 12/12 Java TLC parity required (AOT-cached, GPU, and disqualified checkers tracked separately)";

const SECONDS = /^([\d.,]+)\s*(ms|s)$/;
const MEGABYTES = /^([\d.,]+)\s*(MB|GB)$/;

const toNumber = (text: string): number => Number(text.replace(/,/g, ""));

/** "4.49 s" -> 4.49, "85.7 ms" -> 0.0857. Null when the text is not a duration. */
export const parseSeconds = (text: string): number | null => {
  const match = SECONDS.exec(text.trim());
  if (match === null) return null;
  const value = toNumber(match[1] ?? "");
  if (!Number.isFinite(value)) return null;
  return match[2] === "ms" ? value / 1000 : value;
};

/** "227 MB" -> 227, "1.16 GB" -> 1160. */
export const parseMegabytes = (text: string): number | null => {
  const match = MEGABYTES.exec(text.trim());
  if (match === null) return null;
  const value = toNumber(match[1] ?? "");
  if (!Number.isFinite(value)) return null;
  return match[2] === "GB" ? value * 1000 : value;
};

export const tigerRowFrom = (stats: Stats): BenchRow | string => {
  const seconds = parseSeconds(stats.suite2_total);
  const megabytes = parseMegabytes(stats.peak_ram);
  if (seconds === null) return `stats.json suite2_total is not a duration: ${JSON.stringify(stats.suite2_total)}`;
  if (megabytes === null) return `stats.json peak_ram is not a size: ${JSON.stringify(stats.peak_ram)}`;
  return { name: "tiger-tla", seconds, megabytes, warmCache: false, isTiger: true };
};

export interface RankedBench {
  readonly rows: ReadonlyArray<BenchRow>;
  readonly speedRank: number;
  readonly instantSpeedRank: number;
  readonly ramRank: number;
  readonly maxSeconds: number;
  readonly maxMegabytes: number;
}

export const rankBench = (tiger: BenchRow): RankedBench => {
  const rows = [tiger, ...RIVAL_ROWS].slice().sort((a, b) => a.seconds - b.seconds);
  const rankBy = (pool: ReadonlyArray<BenchRow>, value: (row: BenchRow) => number): number =>
    1 + pool.filter((row) => !row.isTiger && value(row) < value(tiger)).length;
  return {
    rows,
    speedRank: rankBy(rows, (row) => row.seconds),
    instantSpeedRank: rankBy(rows.filter((row) => !row.warmCache), (row) => row.seconds),
    ramRank: rankBy(rows, (row) => row.megabytes),
    maxSeconds: Math.max(...rows.map((row) => row.seconds)),
    maxMegabytes: Math.max(...rows.map((row) => row.megabytes)),
  };
};
