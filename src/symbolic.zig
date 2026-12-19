//! Opt-in symbolic model checking backend (`--symbolic`, `--symbolic-depth N`):
//! Bounded Model Checking (BMC) + simple-path k-Induction over the pure-Zig `QF_LIA` + Boolean
//! CDCL(T) solver (`smt.zig`).
//!
//! Capabilities:
//! - Huge integer domains (`1..10^9`) and unbounded integers (`Nat`, `Int`) encoded purely via
//!   linear bounds (never enumerated).
//! - Booleans, finite enums (strings & model values with bijective decode table), fixed-shape
//!   records, tuples/fixed sequences, and finite-domain functions (`[D -> R]`, `EXCEPT`,
//!   symbolic `f[i]` via bounded ITE chains).
//! - Polarity-aware Skolemization of `\E v \in lo..hi / Nat / Int : Body` (and `\A` in negative
//!   polarity) plus iterative finite quantifier expansion.
//! - Exact deadlock enabledness encoding (`\E s' : Next(s, s')`) when `check_deadlock` is active;
//!   unsupported action shapes fail loudly with `.runtime_error` instead of silently passing.
//! - Every BMC counterexample is independently replayed and verified through `eval.ModelEnv`
//!   before returning `.invariant` (`rc = 12`) or `.deadlock` (`rc = 11`).
//!
//! Zero runtime recursion and zero `std.Io`/filesystem/thread imports (100% wasm32 compatible).

const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const eval = @import("eval.zig");
const schema_mod = @import("symbolic_schema.zig");
const prover_types = @import("symbolic_prover_types.zig");

const Driver = @import("symbolic_driver.zig").Driver;
const Prover = @import("symbolic_prover.zig").Prover;
const Allocator = std.mem.Allocator;
const ModelEnv = eval.ModelEnv;
const sym_fail = prover_types.sym_fail;
const check_assumptions_sym = prover_types.check_assumptions_sym;
const check_common_preconditions = prover_types.check_common_preconditions;
const prove_unknown_msg = prover_types.prove_unknown_msg;
const check_prove_preconditions = prover_types.check_prove_preconditions;
const sym_error_message = prover_types.sym_error_message;

pub const SymError = schema_mod.SymError;
pub const CtiTriage = prover_types.CtiTriage;
pub const ProveOptions = prover_types.ProveOptions;
pub const VarBinding = prover_types.VarBinding;
pub const VarDiff = prover_types.VarDiff;
pub const CtiResult = prover_types.CtiResult;
pub const ProveResult = prover_types.ProveResult;

pub fn run_symbolic(
    gpa: Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
) error{OutOfMemory}!types.CheckResult {
    assert(env.frozen);
    assert(opts.symbolic);
    if (try check_assumptions_sym(gpa, env)) |r| return r;
    if (check_common_preconditions(env, "Symbolic mode (--symbolic)")) |msg| {
        return sym_fail(gpa, msg);
    }

    var drv: Driver = .{
        .gpa = gpa,
        .env = env,
        .opts = opts,
        .check_deadlock = opts.check_deadlock and env.check_deadlock,
    };
    defer drv.deinit();

    drv.setup() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return sym_fail(gpa, sym_error_message(err, .setup, false));
    };

    return drv.run() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return sym_fail(gpa, sym_error_message(err, .run, false));
    };
}

pub fn prove_model(
    gpa: Allocator,
    env: *ModelEnv,
    opts: ProveOptions,
) error{OutOfMemory}!ProveResult {
    assert(env.frozen);
    assert(opts.triage_depth <= 1024);
    if (try check_prove_preconditions(gpa, env, opts)) |early| return early;
    var prover: Prover = .{ .gpa = gpa, .env = env, .opts = opts };
    defer prover.deinit();
    prover.setup() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return prove_unknown_msg(gpa, sym_error_message(err, .setup, true));
    };
    return prover.run() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return prove_unknown_msg(gpa, sym_error_message(err, .run, true));
    };
}

test {
    _ = @import("symbolic_tests_prove.zig");
    _ = @import("symbolic_tests_soundness.zig");
}
