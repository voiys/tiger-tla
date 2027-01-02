export declare const RC_REJECTED: 1;
export declare const RC_OK: 0;
export declare const RC_INVALID: -1;
export declare const RC_OOM: -2;
export declare const RC_UNSUPPORTED: -3;
export declare const RC_BUSY: -4;

export interface ModuleSource {
  name: string;
  source: string;
}

export interface Workspace {
  root: ModuleSource;
  modules?: readonly ModuleSource[];
  config?: string | null;
}

export interface CheckOptions {
  checkDeadlock?: boolean;
  maxStates?: number;
  maxBytes?: number;
}

export interface TraceOptions {
  maxBytes?: number;
  maxHiddenSteps?: number;
  requireAllActions?: boolean;
  requireAllFields?: boolean;
  checkInvariants?: boolean;
  checkConstraints?: boolean;
}

export interface ObserveOptions {
  schema?: readonly string[];
  baseSchema?: readonly string[];
  loggableFields?: readonly string[] | null;
  badTraces: readonly string[];
  badLabels?: readonly string[];
  legalTraces?: readonly string[];
  onChange?: string | null;
  maxAdd?: number;
  keepActions?: boolean;
  maxHiddenSteps?: number;
  checkInvariants?: boolean;
  checkConstraints?: boolean;
  maxBytes?: number;
}

export type ObserveStatus =
  | "sufficient"
  | "ambiguous_fixable"
  | "ambiguous_unfixable"
  | "legal_trace_rejected"
  | "parse_error"
  | "spec_error"
  | "config_error"
  | "runtime_error"
  | "memory_limit";

export interface MasqueradeWitness {
  bad_index: number;
  label: string;
  lines_processed: number;
  states_matched: number;
  hidden_steps_used: number;
  matched_prefix: string | null;
}

export interface ObserveResult {
  schema_version: 1;
  kind: "observe";
  status: ObserveStatus;
  exit_code: number;
  ambiguous: boolean;
  base_schema: string[];
  loggable_fields: string[];
  candidate_fields: string[];
  masquerading_traces: MasqueradeWitness[];
  minimal_field_sets: string[][];
  recommended_schemas: string[][];
  message: string | null;
}

export interface DiagnosticDetail {
  code: string;
  module: string | null;
  line: number;
  column: number;
  message: string;
}

export interface PrepareDiagnostic {
  schema_version: 1;
  kind: "prepare";
  status: "parse_error" | "config_error" | "runtime_error";
  exit_code: number;
  message: string;
  diagnostic: DiagnosticDetail;
}

export type CheckStatus =
  | "ok"
  | "invariant"
  | "deadlock"
  | "property"
  | "action_property"
  | "assumption"
  | "assertion"
  | "tautology"
  | "parse_error"
  | "config_error"
  | "runtime_error"
  | "state_limit"
  | "memory_limit"
  | "cancelled";

export interface ItfTraceMeta {
  format: "ITF";
  "format-description": string;
  source?: string;
  status?: string;
  violated?: string;
  description?: string;
  varTypes?: Record<string, string>;
}

export interface ItfStateMeta {
  index: number;
  action?: string;
}

export interface ItfState {
  "#meta": ItfStateMeta;
  [variable: string]: unknown;
}

export interface ItfTrace {
  "#meta": ItfTraceMeta;
  vars: string[];
  states: ItfState[];
  loop?: number;
}

export interface ModelMetadata {
  schema_version: 1;
  kind: "metadata";
  status: "ok";
  exit_code: 0;
  module: string;
  variables: string[];
  actions: string[];
  constants: string[];
  invariants: string[];
  properties: string[];
  has_next: boolean;
  check_deadlock: boolean;
}

export interface CheckResult {
  schema_version: 1;
  kind: "check";
  status: CheckStatus;
  exit_code: number;
  used_bitpack: boolean;
  generated: number;
  distinct: number;
  init_generated: number;
  init_distinct: number;
  counters_exact: {
    generated: string;
    distinct: string;
    init_generated: string;
    init_distinct: string;
  };
  depth: number;
  loop_to: number | null;
  violated_name: string | null;
  message: string | null;
  trace_text: string | null;
  trace_itf: ItfTrace | null;
  diagnostic: DiagnosticDetail | null;
}

export interface VarDiff {
  variable: string;
  expected: string;
  observed: string;
}

export type TraceStatus =
  | "ok"
  | "diverged"
  | "coverage_failed"
  | "parse_error"
  | "spec_error"
  | "runtime_error"
  | "memory_limit"
  | "cancelled";

export interface TraceResult {
  schema_version: 1;
  kind: "trace";
  status: TraceStatus;
  exit_code: number;
  lines_processed: number;
  states_matched: number;
  hidden_steps_used: number;
  stutter_count: number;
  diverged_line: number;
  message: string | null;
  violated_invariant: string | null;
  matched_prefix: string | null;
  diffs: VarDiff[];
  candidate_actions: string[];
  covered_actions: string[];
  missing_actions: string[];
  covered_fields: string[];
  missing_fields: string[];
  diagnostic: DiagnosticDetail | null;
}

export interface StepResult {
  schema_version: 1;
  kind: "step";
  status: TraceStatus;
  exit_code: number;
  step: number;
  candidates: number;
  hidden_steps_used: number;
  stutter_count: number;
  diverged_line: number;
  message: string | null;
  violated_invariant: string | null;
  matched_prefix: string | null;
  diffs: VarDiff[];
  candidate_actions: string[];
}

export declare class TigerTlaError extends Error {
  readonly code: number;
  constructor(code: number, message: string);
}

export declare class PrepareRejectedError extends TigerTlaError {
  readonly diagnostic: PrepareDiagnostic | null;
  constructor(diagnostic: PrepareDiagnostic | null);
}

export declare class TraceSession {
  readonly closed: boolean;
  push(obs: string | Record<string, unknown>): StepResult;
  finish(): TraceResult;
  reset(): void;
  close(): void;
  [Symbol.dispose](): void;
}

export declare class Model {
  readonly closed: boolean;
  ensureJitAsync(options?: Pick<CheckOptions, "checkDeadlock">): Promise<boolean>;
  check(options?: CheckOptions): CheckResult;
  checkAsync(options?: CheckOptions): Promise<CheckResult>;
  metadata(): ModelMetadata;
  validateTrace(ndjson: string, options?: TraceOptions): TraceResult;
  observe(options: ObserveOptions): ObserveResult;
  startTraceSession(options?: TraceOptions | null): TraceSession;
  close(): void;
  [Symbol.dispose](): void;
}

export type PrepareOutcome =
  | { ok: true; model: Model }
  | { ok: false; diagnostic: PrepareDiagnostic | null };

export declare class TigerTla {
  readonly abiVersion: number;
  check(workspace: Workspace, options?: CheckOptions): CheckResult;
  checkAsync(workspace: Workspace, options?: CheckOptions): Promise<CheckResult>;
  metadata(workspace: Workspace): ModelMetadata | PrepareDiagnostic;
  validateTrace(workspace: Workspace, ndjson: string, options?: TraceOptions): TraceResult;
  observe(workspace: Workspace, options: ObserveOptions): ObserveResult;
  tryPrepare(workspace: Workspace): PrepareOutcome;
  prepare(workspace: Workspace): Model;
}

export declare function loadTigerTla(
  source?: WebAssembly.Module | BufferSource | Response | URL,
): Promise<TigerTla>;
