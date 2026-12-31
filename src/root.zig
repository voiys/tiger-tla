//! Public Zig API facade for `libtiger_tla` (`@import("tiger_tla")`).
//!
//! Portable, dependency-free TLA+ model checking and reusable-model trace validation.
//! Suitable for trusted in-process workloads (deterministic simulation harnesses, editors,
//! language SDKs, and zero-import WASM).

const internal = @import("tiger_tla_internal");
const api = internal.api;
const json_v1 = internal.json_v1;

pub const abi_version = api.abi_version;
pub const json_schema_version = json_v1.schema_version;
pub const max_workspace_modules = api.max_workspace_modules;

pub const Error = api.Error;
pub const Source = api.Source;
pub const Workspace = api.Workspace;
pub const Limits = api.Limits;
pub const Control = api.Control;
pub const CheckOptions = api.CheckOptions;
pub const TraceOptions = api.TraceOptions;
pub const ObserveOptions = api.ObserveOptions;
pub const CheckStatus = api.CheckStatus;
pub const TraceStatus = api.TraceStatus;
pub const ObserveStatus = api.ObserveStatus;
pub const Diagnostic = api.Diagnostic;
pub const CheckResult = api.CheckResult;
pub const VarDiff = api.VarDiff;
pub const TraceResult = api.TraceResult;
pub const MasqueradeWitness = api.MasqueradeWitness;
pub const ObserveResult = api.ObserveResult;
pub const StepResult = api.StepResult;
pub const PrepareResult = api.PrepareResult;
pub const ModelMetadata = internal.api_meta.ModelMetadata;
pub const MetadataResult = internal.api.MetadataResult;
pub const Model = api.Model;
pub const TraceSession = api.TraceSession;

pub const prepare = api.prepare;
pub const check = api.check;
pub const metadata = internal.api.metadata;
pub const validateTrace = api.validateTrace;
pub const observe = api.observe;
pub const formatCheckJson = json_v1.format_check_json;
pub const formatMetadataJson = internal.json_v1.format_metadata_json;
pub const formatTraceJson = json_v1.format_trace_json;
pub const formatObserveJson = json_v1.format_observe_json;
pub const formatStepJson = json_v1.format_step_json;
pub const formatDiagnosticJson = json_v1.format_diagnostic_json;
