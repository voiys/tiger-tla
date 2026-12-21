//! BTOR2 hardware model-checking exporter, witness decoder, and external IC3/PDR solver bridge
//! (`--export-btor2 FILE`, `--symbolic=ic3`, `--ic3-solver PATH`).
//!
//! Lowers finite-domain TLA+ specifications (leveraging `gpu_lower.infer_btor_layout` with an
//! iterative AST domain-inference fallback) into standard BTOR2 (Niemetz et al., CAV 2018):
//! - `sort bitvec W`, `state` nodes with exact bit-widths and non-power-of-two domain `constraint`s
//! - deterministic constant `init` when `Init` is a singleton, or a 1-bit `__init_done` latch +
//!   primary `input`s so multi-state `Init` sets work uniformly across all BTOR2 solvers
//! - disjunctive `Next` transition logic via action-selector `input`s, guards, `ite` updates, and
//!   TLA+ stuttering (`[Next]_vars`) so deadlock states never mask invariant violations
//! - `bad` nodes for each negated safety `INVARIANT` (and optional deadlock) with TLA+ symbol names
//! - BTOR2 witness (`sat`/`unsat`) parser + topological DAG circuit simulator + independent
//!   `eval.ModelEnv` trace replay verifier (100% sound: zero false counterexamples).
//!
//! Zero runtime recursion. OS process/file I/O is guarded for `wasm32-freestanding`.

const btor2_compiler = @import("btor2_compiler.zig");
const btor2_decode = @import("btor2_decode.zig");
const btor2_loaded = @import("btor2_loaded.zig");
const btor2_solver = @import("btor2_solver.zig");
const btor2_types = @import("btor2_types.zig");
const btor2_witness = @import("btor2_witness.zig");

pub const BtorError = btor2_types.BtorError;
pub const ExportOptions = btor2_types.ExportOptions;
pub const Ic3Options = btor2_types.Ic3Options;
pub const BadKind = btor2_types.BadKind;
pub const BadProp = btor2_types.BadProp;
pub const StateFieldMeta = btor2_types.StateFieldMeta;
pub const InputMeta = btor2_types.InputMeta;
pub const ScalarKind = btor2_types.ScalarKind;
pub const ScalarDomain = btor2_types.ScalarDomain;
pub const VarKind = btor2_types.VarKind;
pub const RecFieldMeta = btor2_types.RecFieldMeta;
pub const VarMeta = btor2_types.VarMeta;
pub const ExportedModel = btor2_types.ExportedModel;
pub const ExportSummary = btor2_types.ExportSummary;
pub const BtorOp = btor2_types.BtorOp;
pub const BtorNode = btor2_types.BtorNode;
pub const Bv256 = btor2_types.Bv256;

pub const export_model = btor2_compiler.export_model;
pub const WitnessVerdict = btor2_witness.WitnessVerdict;
pub const BitAssign = btor2_witness.BitAssign;
pub const WitnessFrame = btor2_witness.WitnessFrame;
pub const ParsedWitness = btor2_witness.ParsedWitness;
pub const parse_witness = btor2_witness.parse_witness;
pub const FrameStates = btor2_witness.FrameStates;
pub const simulate_witness = btor2_witness.simulate_witness;
pub const free_frame_states = btor2_witness.free_frame_states;
pub const decode_and_verify_witness = btor2_decode.decode_and_verify_witness;
pub const SolverKind = btor2_solver.SolverKind;
pub const DetectedSolver = btor2_solver.DetectedSolver;
pub const classify_solver = btor2_solver.classify_solver;
pub const build_solver_argv = btor2_solver.build_solver_argv;
pub const detect_solver = btor2_solver.detect_solver;
pub const run_ic3 = btor2_solver.run_ic3;
pub const unencoded_obligation = btor2_solver.unencoded_obligation;
pub const ic3_fallback_reason = btor2_solver.ic3_fallback_reason;
pub const ic3_fallback_reason_file = btor2_solver.ic3_fallback_reason_file;
pub const LoadedSpec = btor2_loaded.LoadedSpec;
pub const export_file = btor2_loaded.export_file;
pub const run_ic3_file = btor2_loaded.run_ic3_file;

// ==================================================================== Unit tests

test {
    _ = @import("btor2_tests_export.zig");
}
