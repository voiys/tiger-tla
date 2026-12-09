/**
 * Diátaxis docs catalog (P-04a).
 *
 * This directory is imported by the Edge Worker (`seo.ts`, `markdown.ts`,
 * `og.ts`, the agent index) and by the client docs UI, so every file in it is
 * plain data and pure string functions: no DOM, no browser API, no CSS import,
 * no side effect at module scope.
 *
 * Ground truth: `src/main.zig` (usage text, lines 199-254), `docs/LSP.md`,
 * `src/wasm.zig`, `bench/PROGRESSION.md`, and runs of `tiger-tla 0.9.0`.
 */
import type { CliFlagDef, DocEntry, DocQuadrant, ExitCodeEntry } from "../../contracts.ts";
import { CLI_FLAGS as FLAGS, EXIT_CODES as CODES } from "./cli.ts";
import { architecture } from "./explanation/architecture.ts";
import { benchmarks } from "./explanation/benchmarks.ts";
import { porAndSymbolic } from "./explanation/por-and-symbolic.ts";
import { editorLsp } from "./guides/editor-lsp.ts";
import { largeStateSpaces } from "./guides/large-state-spaces.ts";
import { migrateFromTlc } from "./guides/migrate-from-tlc.ts";
import { pluscal } from "./guides/pluscal.ts";
import { traceConformance } from "./guides/trace-conformance.ts";
import { cliReference } from "./reference/cli.ts";
import { lspReference } from "./reference/lsp.ts";
import { tlaSyntax } from "./reference/tla-syntax.ts";
import { wasmApi } from "./reference/wasm-api.ts";
import type { DocArticle } from "./support.ts";
import { ciVerification } from "./tutorials/ci-verification.ts";
import { firstSpec } from "./tutorials/first-spec.ts";

export type { DocArticle, DocHeading } from "./support.ts";
export { DOCS_UPDATED_AT } from "./support.ts";
export { CLI_FLAG_CATEGORIES, flagSignature, flagsInCategory } from "./cli.ts";
export type { CliFlagCategory } from "./cli.ts";

/** Quadrants in reading order: learn, do, look up, understand. */
export const DOC_QUADRANTS: ReadonlyArray<DocQuadrant> = ["tutorials", "guides", "reference", "explanation"];

/**
 * Every article, grouped by quadrant and sorted by `order` inside it. Each
 * entry satisfies the frozen `DocEntry` contract; `DocArticle` adds derived
 * fields (`summary`, `directAnswerLead`, `headings`, `bodyMarkdown`,
 * `ogImagePath`, `updatedAt`).
 */
export const DOCS_CATALOG: ReadonlyArray<DocArticle> = [
  firstSpec,
  ciVerification,
  migrateFromTlc,
  pluscal,
  traceConformance,
  editorLsp,
  largeStateSpaces,
  cliReference,
  tlaSyntax,
  lspReference,
  wasmApi,
  architecture,
  benchmarks,
  porAndSymbolic,
];

/** Every flag in the usage text of `src/main.zig`, grouped by category. */
export const CLI_FLAGS: ReadonlyArray<CliFlagDef> = FLAGS;

/** The 13 exit codes of the usage text, ascending. */
export const EXIT_CODES: ReadonlyArray<ExitCodeEntry> = CODES;

/** The article at `/docs/<quadrant>/<slug>`, or `undefined` when there is none. */
export const findDoc = (quadrant: string, slug: string): DocArticle | undefined =>
  DOCS_CATALOG.find((entry) => entry.quadrant === quadrant && entry.slug === slug);

/** The articles of one quadrant, in `order`. */
export const docsInQuadrant = (quadrant: DocQuadrant): ReadonlyArray<DocArticle> =>
  DOCS_CATALOG.filter((entry) => entry.quadrant === quadrant);

/** Compile-time proof that the catalog is assignable to the frozen contract type. */
const _contract: ReadonlyArray<DocEntry> = DOCS_CATALOG;
void _contract;
