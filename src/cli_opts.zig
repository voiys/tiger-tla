//! CLI option types, exit codes, and spec/config path resolution.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;

/// Exit code for command-line usage errors (TLC and fasttlc use 1).
pub const exit_usage: u8 = 1;

pub const library_dirs_cap: usize = 16;

pub const observation_cap: usize = tiger_tla.vacuity.observations_cap;

pub const workers_max: u32 = 1024;

comptime {
    assert(exit_usage != 0);
    assert(workers_max >= 1);
}

pub const ParseError = error{
    MissingValue,
    BadWorkers,
    ZeroWorkers,
    BadTier,
    BadTraceFormat,
    BadGpuTarget,
    BadNumber,
    MultipleSpecs,
    MissingSpec,
    UnknownOption,
    UnsupportedMainClass,
};

/// The argument a parse error is about (borrowed from argv).
pub const Diagnostic = struct {
    arg: []const u8 = "",
    other: []const u8 = "",
};

pub const CliOptions = struct {
    spec: ?[]const u8 = null,
    config: ?[]const u8 = null,
    metadir: ?[]const u8 = null,
    workers: u32 = 1,
    auto_workers: bool = false,
    workers_explicit: bool = false,
    check_deadlock: bool = true,
    json: bool = false,
    cleanup: bool = false,
    no_generate_spec_te: bool = false,
    no_warning: bool = false,
    terse: bool = false,
    tool: bool = false,
    help: bool = false,
    show_version: bool = false,
    java_shim: bool = false,
    tier_mode: types.TierMode = .auto,
    simulate: bool = false,
    sim_seed: u64 = 0,
    sim_seed_set: bool = false,
    sim_aril: u64 = 0,
    sim_depth: u32 = 100,
    sim_num: u64 = 0,
    sim_stats: bool = false,
    sim_file: ?[]const u8 = null,
    dump_path: ?[]const u8 = null,
    dump_dot: bool = false,
    dump_trace_entries: [16]types.DumpTraceSpec = undefined,
    dump_trace_count: u8 = 0,
    load_trace_format: ?types.LoadTraceFormat = null,
    load_trace_path: ?[]const u8 = null,
    dump_itf: ?[]const u8 = null,
    dump_mermaid: ?[]const u8 = null,
    mermaid_style: tiger_tla.trace_viz.MermaidStyle = .state,
    dump_svg: ?[]const u8 = null,
    svg_theme: tiger_tla.trace_viz.SvgTheme = .dark,
    continue_on_error: bool = false,
    max_set_size: u64 = 0,
    apply_view: bool = false,
    exact_keys: bool = false,
    por: bool = false,
    dfid_depth: u32 = 0,
    diff_trace: bool = false,
    store_dir: ?[]const u8 = null,
    recover_dir: ?[]const u8 = null,
    checkpoint_mins: u32 = 0,
    checkpoint_levels: u32 = 0,
    fp_index: u8 = 0,
    fp_mem_mib: u32 = 0,
    symbolic: bool = false,
    symbolic_depth: u32 = 32,
    auto_symmetry: bool = false,
    library_entries: [library_dirs_cap][]const u8 = undefined,
    library_count: u8 = 0,
    prove: bool = false,
    triage_depth: u32 = 8,
    trace_path: ?[]const u8 = null,
    trace_format: tiger_tla.itf.TraceFormat = .auto,
    max_hidden_steps: u32 = 0,
    require_all_actions: bool = false,
    require_all_fields: bool = false,
    max_stutters: ?u32 = null,
    use_cache: bool = false,
    cache_dir: []const u8 = ".tgr_cache",
    unicode: bool = false,
    auto_cfg: bool = false,
    vacuity: bool = false,
    observation_entries: [observation_cap][]const u8 = undefined,
    observation_count: u8 = 0,
    export_btor2_path: ?[]const u8 = null,
    ic3_solver: ?[]const u8 = null,
    symbolic_ic3: bool = false,
    portfolio: bool = false,
    hunters: u32 = 0,
    gpu: bool = false,
    gpu_sim: bool = false,
    dump_gpu_target: ?tiger_tla.gpu_msl.Target = null,
    dump_gpu_path: ?[]const u8 = null,
    perf_report: bool = false,

    pub fn observations(self: *const CliOptions) []const []const u8 {
        assert(self.observation_count <= observation_cap);
        assert(self.workers >= 1);
        return self.observation_entries[0..self.observation_count];
    }

    pub fn library_dirs(self: *const CliOptions) []const []const u8 {
        assert(self.library_count <= library_dirs_cap);
        assert(self.triage_depth <= 1024);
        return self.library_entries[0..self.library_count];
    }

    pub fn dump_traces(self: *const CliOptions) []const types.DumpTraceSpec {
        assert(self.dump_trace_count <= self.dump_trace_entries.len);
        assert(self.workers >= 1);
        return self.dump_trace_entries[0..self.dump_trace_count];
    }

    pub fn add_library_list(self: *CliOptions, raw: []const u8) void {
        assert(self.library_count <= library_dirs_cap);
        assert(raw.len < std.math.maxInt(u32));
        const sep: u8 = if (comptime builtin.target.os.tag == .windows) ';' else ':';
        var it = std.mem.splitScalar(u8, raw, sep);
        while (it.next()) |item| {
            if (item.len == 0) continue;
            if (self.library_count >= library_dirs_cap) break;
            self.library_entries[self.library_count] = item;
            self.library_count += 1;
        }
    }

    pub fn trace_options(self: *const CliOptions) tiger_tla.trace.TraceOptions {
        assert(self.max_hidden_steps <= 1024);
        assert(self.workers >= 1);
        return .{
            .max_hidden_steps = self.max_hidden_steps,
            .require_all_actions = self.require_all_actions,
            .require_all_fields = self.require_all_fields,
            .max_stutters = self.max_stutters,
            .json_output = self.json,
            .diff_trace = true,
        };
    }

    pub fn check_options(self: *const CliOptions) types.CheckOptions {
        assert(self.workers >= 1);
        assert(self.workers <= workers_max);
        const ckpt_dir: ?[]const u8 = if (self.store_dir) |d|
            d
        else if (self.metadir) |d|
            d
        else if (self.checkpoint_mins > 0 or self.checkpoint_levels > 0)
            "states"
        else
            null;
        return .{
            .workers = self.workers,
            .auto_workers = self.auto_workers,
            .check_deadlock = self.check_deadlock,
            .json_output = self.json,
            .quiet = self.terse,
            .tier_mode = self.tier_mode,
            .simulate = self.simulate,
            .sim_seed = self.sim_seed,
            .sim_seed_set = self.sim_seed_set,
            .sim_aril = self.sim_aril,
            .sim_depth = self.sim_depth,
            .sim_num = self.sim_num,
            .sim_stats = self.sim_stats,
            .sim_file = self.sim_file,
            .dump_path = self.dump_path,
            .dump_dot = self.dump_dot,
            .dump_traces = self.dump_traces(),
            .load_trace_format = self.load_trace_format,
            .load_trace_path = self.load_trace_path,
            .continue_on_error = self.continue_on_error,
            .max_set_size = self.max_set_size,
            .apply_view = self.apply_view,
            .no_warning = self.no_warning,
            .echo_prints = !self.json and !self.terse,
            .exact_keys = self.exact_keys,
            .por = self.por,
            .dfid_depth = self.dfid_depth,
            .diff_trace = self.diff_trace,
            .store_dir = self.store_dir,
            .checkpoint_dir = ckpt_dir,
            .recover_dir = self.recover_dir,
            .checkpoint_mins = self.checkpoint_mins,
            .checkpoint_levels = self.checkpoint_levels,
            .fp_index = self.fp_index,
            .fp_mem_mib = self.fp_mem_mib,
            .symbolic = self.symbolic,
            .symbolic_depth = self.symbolic_depth,
            .auto_symmetry = self.auto_symmetry,
            .library_dirs = self.library_dirs(),
            .prove = self.prove,
            .triage_depth = self.triage_depth,
            .use_cache = self.use_cache,
            .cache_dir = self.cache_dir,
        };
    }
};

/// TLC options that take one value and do not change the checking result here
/// (fingerprint/storage tuning, coverage, liveness timing).
pub const ignored_with_value = [_][]const u8{
    "-fpbits", "-coverage", "-lncheck",
};

/// TLC options without a value that do not change the checking result here.
pub const ignored_flags = [_][]const u8{"-gzip"};

// ---- paths ----

pub const SpecPaths = struct {
    spec_path: []u8,
    config_path: []u8,
    module_name: []const u8,

    pub fn deinit(self: *SpecPaths, gpa: std.mem.Allocator) void {
        assert(self.spec_path.len > 0);
        assert(self.config_path.len > 0);
        gpa.free(self.spec_path);
        gpa.free(self.config_path);
        self.* = undefined;
    }
};

/// `Foo` -> `Foo.tla`; the config defaults to `Foo.cfg` next to the spec, and `.cfg` is appended
/// to an explicit `-config` name that lacks it (as TLC does).
pub fn resolve_paths(gpa: std.mem.Allocator, spec: []const u8, config: ?[]const u8) !SpecPaths {
    assert(spec.len > 0);
    if (config) |c| assert(c.len > 0);
    const resolved = try tiger_tla.mutate.resolve_spec_paths(gpa, spec, config);
    const file = std.fs.path.basename(resolved.spec_path);
    return .{
        .spec_path = resolved.spec_path,
        .config_path = resolved.config_path,
        .module_name = file[0 .. file.len - ".tla".len],
    };
}
