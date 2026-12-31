const std = @import("std");

const SdkProfile = enum { portable, native };
const pkg_version: []const u8 = @import("build.zig.zon").version;

const BuildCfg = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    strip: bool,
    cli_metal: bool,
    cli_hip: bool,
    sdk_threads: bool,
    sdk_jit: bool,
    sdk_metal: bool,
    dst_yield: bool,
    is_free: bool,
    wasm_optimize: std.lang.Optimize,
    test_filter: ?[]const u8,
};

fn parse_sdk_opts(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
) struct { threads: bool, jit: bool, metal: bool, is_free: bool } {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const profile = b.option(
        SdkProfile,
        "sdk-profile",
        "SDK capability profile: portable (default, no threads/JIT/Metal) or native",
    ) orelse .portable;
    const threads = b.option(
        bool,
        "sdk-threads",
        "Enable worker threads and packed JIT tier in tiger_tla SDK",
    ) orelse (profile == .native);
    const jit = b.option(
        bool,
        "sdk-jit",
        "Enable native executable-memory JIT in tiger_tla SDK",
    ) orelse (profile == .native);
    const metal = b.option(
        bool,
        "sdk-metal",
        "Link Metal.framework into tiger_tla SDK (macOS only; default false)",
    ) orelse false;
    if (metal and target.result.os.tag != .macos) {
        std.debug.panic("-Dsdk-metal=true is only supported for macOS targets", .{});
    }
    const is_free = target.result.cpu.arch == .wasm32 or target.result.os.tag == .freestanding;
    if (is_free and (threads or jit)) {
        std.debug.panic("-Dsdk-threads and -Dsdk-jit are unsupported on freestanding/WASM", .{});
    }
    std.debug.assert(!metal or target.result.os.tag == .macos);
    return .{ .threads = threads, .jit = jit, .metal = metal, .is_free = is_free };
}

fn parse_build_cfg(b: *std.Build) BuildCfg {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(
        std.lang.Optimize,
        "optimize",
        "Prioritize performance, safety, or binary size (default: safe)",
    ) orelse .safe;
    const strip = b.option(
        bool,
        "strip",
        "Strip debug info from artifacts (keeps ReleaseSafe checks; default: non-Debug)",
    ) orelse (optimize != .debug);
    const enable_metal = b.option(
        bool,
        "metal",
        "Link Apple Silicon Metal.framework runtime bridge into CLI on macOS",
    ) orelse (target.result.os.tag == .macos and
        target.result.cpu.arch == .aarch64 and
        b.graph.host.result.os.tag == .macos);
    const hip_ok = target.result.os.tag == .linux and !target.result.abi.isMusl();
    const enable_hip = b.option(
        bool,
        "hip",
        "Enable AMD ROCm/HIP dlopen runtime bridge in CLI on Linux glibc",
    ) orelse hip_ok;
    const wasm_optimize = b.option(
        std.lang.Optimize,
        "wasm-optimize",
        "Optimization mode for WASM artifacts (default: fast)",
    ) orelse .fast;
    const test_filter = b.option(
        []const u8,
        "test-filter",
        "Only run unit tests whose name contains this substring",
    );
    const dst_yield = b.option(
        bool,
        "dst_yield",
        "Enable comptime concurrency DST yield/stale-read hooks (default: false)",
    ) orelse false;
    const sdk = parse_sdk_opts(b, target);
    std.debug.assert(pkg_version.len > 0);
    return .{
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .cli_metal = enable_metal and target.result.os.tag == .macos,
        .cli_hip = enable_hip and hip_ok,
        .sdk_threads = sdk.threads,
        .sdk_jit = sdk.jit,
        .sdk_metal = sdk.metal,
        .dst_yield = dst_yield and !sdk.is_free,
        .is_free = sdk.is_free,
        .wasm_optimize = wasm_optimize,
        .test_filter = test_filter,
    };
}

fn add_c_sdk_lib(
    b: *std.Build,
    cfg: BuildCfg,
    linkage: std.builtin.LinkMode,
    pub_mod: *std.Build.Module,
    sdk_engine_mod: *std.Build.Module,
) *std.Build.Step.Compile {
    std.debug.assert(pkg_version.len > 0);
    const lib = b.addLibrary(.{
        .name = "tiger_tla",
        .linkage = linkage,
        .version = if (linkage == .dynamic) .{ .major = 1, .minor = 0, .patch = 0 } else null,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/c_api.zig"),
            .target = cfg.target,
            .optimize = cfg.optimize,
            .strip = cfg.strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "tiger_tla", .module = pub_mod },
                .{ .name = "tiger_tla_internal", .module = sdk_engine_mod },
            },
        }),
    });
    if (linkage == .static) lib.bundle_compiler_rt = true;
    lib.installHeader(b.path("include/tiger_tla.h"), "tiger_tla.h");
    lib.installHeader(b.path("include/tiger_tla.hpp"), "tiger_tla.hpp");
    return lib;
}

fn add_sdk_steps(
    b: *std.Build,
    cfg: BuildCfg,
    pub_mod: *std.Build.Module,
    sdk_engine_mod: *std.Build.Module,
    install_exe: *std.Build.Step.InstallArtifact,
) struct { static: *std.Build.Step.Compile, shared: *std.Build.Step.Compile } {
    std.debug.assert(pkg_version.len > 0);
    const c_lib = add_c_sdk_lib(b, cfg, .static, pub_mod, sdk_engine_mod);
    const install_sdk = b.addInstallArtifact(c_lib, .{});
    const install_pc = add_pkgconfig_install(b, cfg.target, cfg.sdk_threads, cfg.sdk_metal);
    const sdk_step = b.step(
        "sdk",
        "Build and install libtiger_tla.a, tiger_tla.h, and tiger_tla.pc",
    );
    sdk_step.dependOn(&install_sdk.step);
    sdk_step.dependOn(&install_pc.step);

    const c_shared = add_c_sdk_lib(b, cfg, .dynamic, pub_mod, sdk_engine_mod);
    const install_shared = b.addInstallArtifact(c_shared, .{});
    const sdk_shared_step = b.step(
        "sdk-shared",
        "Build and install shared libtiger_tla, tiger_tla.h, and tiger_tla.pc",
    );
    sdk_shared_step.dependOn(&install_shared.step);
    sdk_shared_step.dependOn(&install_pc.step);

    const dist_step = b.step("dist", "Build and install ttla CLI and C SDK");
    dist_step.dependOn(&install_exe.step);
    dist_step.dependOn(&install_sdk.step);
    dist_step.dependOn(&install_pc.step);
    return .{ .static = c_lib, .shared = c_shared };
}

const EngineOpts = struct {
    metal: bool = false,
    hip: bool = false,
    threads: bool = false,
    jit: bool = false,
    hosted_io: bool = false,
    dst_yield: bool = false,
};

pub fn build(b: *std.Build) void {
    const cfg = parse_build_cfg(b);
    const sdk_engine_mod = make_engine_mod(b, cfg.target, cfg.optimize, .{
        .metal = cfg.sdk_metal,
        .threads = cfg.sdk_threads and !cfg.is_free,
        .jit = cfg.sdk_jit and !cfg.is_free,
        .dst_yield = cfg.dst_yield,
    });
    const pub_mod = b.addModule("tiger_tla", .{
        .root_source_file = b.path("src/root.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .imports = &.{.{ .name = "tiger_tla_internal", .module = sdk_engine_mod }},
    });
    const cli_engine_mod = make_engine_mod(b, cfg.target, cfg.optimize, .{
        .metal = cfg.cli_metal,
        .hip = cfg.cli_hip,
        .threads = !cfg.is_free,
        .jit = !cfg.is_free,
        .hosted_io = !cfg.is_free,
        .dst_yield = cfg.dst_yield,
    });
    const cli_pub_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .imports = &.{.{ .name = "tiger_tla_internal", .module = cli_engine_mod }},
    });
    const exe = b.addExecutable(.{
        .name = "ttla",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = cfg.target,
            .optimize = cfg.optimize,
            .strip = cfg.strip,
            .imports = &.{
                .{ .name = "tiger_tla", .module = cli_pub_mod },
                .{ .name = "tiger_tla_internal", .module = cli_engine_mod },
            },
        }),
    });
    attach_cli_skill_imports(b, exe.root_module);
    const install_exe = b.addInstallArtifact(exe, .{});
    b.getInstallStep().dependOn(&install_exe.step);

    const libs = add_sdk_steps(b, cfg, pub_mod, sdk_engine_mod, install_exe);
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(&install_exe.step);
    run_cmd.addPassthruArgs();
    b.step("run", "Run ttla (tiger-tla)").dependOn(&run_cmd.step);

    add_tests(b, cfg, cli_engine_mod, cli_pub_mod, sdk_engine_mod, pub_mod, libs.static);
    add_embed_targets(b, cfg.target, cfg.optimize, pub_mod, libs.static, libs.shared);
    add_wasm_targets(b, cfg.wasm_optimize);
    add_style_check(b);
    add_lint_steps(b);
}

fn make_engine_opts(b: *std.Build, eo: EngineOpts) *std.Build.Step.Options {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    std.debug.assert(pkg_version.len > 0);
    const opts = b.addOptions();
    opts.addOption([]const u8, "version", pkg_version);
    opts.addOption(bool, "enable_metal", eo.metal);
    opts.addOption(bool, "enable_hip", eo.hip);
    opts.addOption(bool, "enable_threads", eo.threads);
    opts.addOption(bool, "enable_jit", eo.jit);
    opts.addOption(bool, "enable_hosted_io", eo.hosted_io);
    opts.addOption(bool, "dst_yield", eo.dst_yield);
    return opts;
}

fn make_engine_mod(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    eo: EngineOpts,
) *std.Build.Module {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const opts = make_engine_opts(b, eo);
    const mod = b.createModule(.{
        .root_source_file = b.path("src/internal.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.addOptions("build_options", opts);
    if (eo.metal) attach_metal_bridge(b, mod, target);
    if (eo.hip) mod.link_libc = true;
    return mod;
}

fn add_pkgconfig_install(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    sdk_threads: bool,
    sdk_metal: bool,
) *std.Build.Step.InstallFile {
    std.debug.assert(pkg_version.len > 0);
    const libs_priv: []const u8 = switch (target.result.os.tag) {
        .macos => if (sdk_metal)
            "-lc -framework Metal -framework Foundation"
        else
            "-lc",
        .windows => "-lkernel32 -lntdll",
        else => if (sdk_threads) "-lc -lm -lpthread" else "-lc -lm",
    };
    const pc_text = b.fmt(
        \\prefix=${{pcfiledir}}/../..
        \\exec_prefix=${{prefix}}
        \\libdir=${{exec_prefix}}/lib
        \\includedir=${{prefix}}/include
        \\
        \\Name: tiger_tla
        \\Description: Embeddable TLA+ model checker and trace validator
        \\Version: {s}
        \\Libs: -L${{libdir}} -ltiger_tla
        \\Libs.private: {s}
        \\Cflags: -I${{includedir}}
        \\
    , .{ pkg_version, libs_priv });
    const wf = b.addWriteFiles();
    const pc_file = wf.add("tiger_tla.pc", pc_text);
    return b.addInstallFileWithDir(pc_file, .lib, "pkgconfig/tiger_tla.pc");
}

fn add_filtered_test(
    b: *std.Build,
    cfg: BuildCfg,
    root_module: *std.Build.Module,
) *std.Build.Step.Run {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const filter_one = [1][]const u8{cfg.test_filter orelse ""};
    const filters: []const []const u8 = if (cfg.test_filter != null) &filter_one else &.{};
    std.debug.assert(filters.len <= 1);
    return b.addRunArtifact(b.addTest(.{
        .root_module = root_module,
        .filters = filters,
    }));
}

fn add_mod_test(
    b: *std.Build,
    cfg: BuildCfg,
    src_path: []const u8,
    imports: []const std.Build.Module.Import,
) *std.Build.Step.Run {
    std.debug.assert(src_path.len > 0);
    const mod = b.createModule(.{
        .root_source_file = b.path(src_path),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .imports = imports,
    });
    return add_filtered_test(b, cfg, mod);
}

fn add_suite_test(
    b: *std.Build,
    cfg: BuildCfg,
    suite_name: []const u8,
    step_name: ?[]const u8,
    desc: []const u8,
    with_metal: bool,
) *std.Build.Step.Run {
    std.debug.assert(suite_name.len > 0);
    const use_metal = with_metal and cfg.cli_metal;
    const use_hip = with_metal and cfg.cli_hip;
    const test_opts = b.addOptions();
    test_opts.addOption([]const u8, "suite", suite_name);
    const mod = b.createModule(.{
        .root_source_file = b.path("src/test_suites.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
    });
    mod.addOptions("build_options", make_engine_opts(b, .{
        .metal = use_metal,
        .hip = use_hip,
        .threads = !cfg.is_free,
        .jit = !cfg.is_free,
        .hosted_io = !cfg.is_free,
        .dst_yield = cfg.dst_yield,
    }));
    mod.addOptions("test_options", test_opts);
    if (use_metal) attach_metal_bridge(b, mod, cfg.target);
    if (use_hip) mod.link_libc = true;
    const run = add_filtered_test(b, cfg, mod);
    if (step_name) |sn| {
        std.debug.assert(desc.len > 0);
        b.step(sn, desc).dependOn(&run.step);
    }
    return run;
}

const SuiteSpec = struct { suite: []const u8, step: []const u8, desc: []const u8, metal: bool };

fn add_layer_test_steps(
    b: *std.Build,
    cfg: BuildCfg,
    run_exe_tests: *std.Build.Step.Run,
) struct { all: *std.Build.Step.Run, core: *std.Build.Step.Run, tools: *std.Build.Step.Run } {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const specs = [_]SuiteSpec{
        .{
            .suite = "parser",
            .step = "test-parser",
            .desc = "Run parser/lexer/AST/PlusCal tests",
            .metal = false,
        },
        .{
            .suite = "eval",
            .step = "test-eval",
            .desc = "Run value/stdlib/evaluator tests",
            .metal = false,
        },
        .{
            .suite = "bfs",
            .step = "test-bfs",
            .desc = "Run IR/BFS/POR/symmetry/liveness/cache tests",
            .metal = false,
        },
        .{
            .suite = "gpu",
            .step = "test-gpu",
            .desc = "Run GPU lowering/MSL/sim/Metal tests",
            .metal = true,
        },
        .{
            .suite = "jit",
            .step = "test-jit",
            .desc = "Run x64/arm64 JIT and AOT runtime tests",
            .metal = false,
        },
    };
    for (specs) |s| _ = add_suite_test(b, cfg, s.suite, s.step, s.desc, s.metal);
    add_gpu_validate_step(b, cfg);
    const run_core = add_suite_test(
        b,
        cfg,
        "core",
        "test-core",
        "Run core engine tests (excludes leaf tools, C-API, fuzzer, WASM)",
        true,
    );
    const run_tools = add_suite_test(
        b,
        cfg,
        "tools",
        "test-tools",
        "Run leaf tooling tests (symbolic, SMT, btor2, LSP, DAP, trace, API)",
        false,
    );
    const run_all = add_suite_test(b, cfg, "all", null, "", true);
    const cli_step = b.step(
        "test-cli",
        "Run core engine and ttla CLI tests (fast inner-loop gate)",
    );
    cli_step.dependOn(&run_core.step);
    cli_step.dependOn(&run_exe_tests.step);
    std.debug.assert(pkg_version.len > 0);
    return .{ .all = run_all, .core = run_core, .tools = run_tools };
}

fn add_gpu_validate_step(b: *std.Build, cfg: BuildCfg) void {
    std.debug.assert(pkg_version.len > 0);
    const val_run = add_suite_test(
        b,
        cfg,
        "gpu",
        "test-gpu-validate",
        "Run GPU lowering/MSL/sim/Metal tests under MTL_SHADER_VALIDATION=1",
        true,
    );
    val_run.setEnvironmentVariable("MTL_SHADER_VALIDATION", "1");
}

fn add_dst_concurrency_test(b: *std.Build, cfg: BuildCfg) void {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const dst_conc_mod = b.createModule(.{
        .root_source_file = b.path("src/dst_concurrency_tests.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
    });
    const opts = make_engine_opts(b, .{
        .threads = !cfg.is_free,
        .jit = !cfg.is_free,
        .hosted_io = !cfg.is_free,
        .dst_yield = true,
    });
    dst_conc_mod.addOptions("build_options", opts);
    const run_dst_conc = add_filtered_test(b, cfg, dst_conc_mod);
    b.step(
        "test-dst-concurrency",
        "Run multi-seed concurrency DST stress tests with -Ddst_yield=true",
    ).dependOn(&run_dst_conc.step);
}

fn add_tests(
    b: *std.Build,
    cfg: BuildCfg,
    cli_engine_mod: *std.Build.Module,
    cli_pub_mod: *std.Build.Module,
    sdk_engine_mod: *std.Build.Module,
    pub_mod: *std.Build.Module,
    c_lib: *std.Build.Step.Compile,
) void {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const cli_imports = [_]std.Build.Module.Import{
        .{ .name = "tiger_tla", .module = cli_pub_mod },
        .{ .name = "tiger_tla_internal", .module = cli_engine_mod },
    };
    const exe_test_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = cfg.target,
        .optimize = cfg.optimize,
        .imports = &cli_imports,
    });
    attach_cli_skill_imports(b, exe_test_mod);
    const run_exe_tests = add_filtered_test(b, cfg, exe_test_mod);
    const run_c_tests = add_filtered_test(b, cfg, c_lib.root_module);

    const fuzz_exe = b.addExecutable(.{
        .name = "fuzzer",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/fuzzer.zig"),
            .target = cfg.target,
            .optimize = cfg.optimize,
            .imports = &cli_imports,
        }),
    });
    const run_fuzz = b.addRunArtifact(fuzz_exe);
    run_fuzz.addPassthruArgs();
    b.step(
        "fuzz",
        "Run the differential fuzzer (-- --seed N --iters M --tlc /abs/path/to/tlc)",
    ).dependOn(&run_fuzz.step);

    const run_fuzz_tests = add_filtered_test(b, cfg, fuzz_exe.root_module);
    const run_wasm_tests = add_mod_test(b, cfg, "src/wasm.zig", &.{
        .{ .name = "tiger_tla", .module = pub_mod },
        .{ .name = "tiger_tla_internal", .module = sdk_engine_mod },
    });
    const run_wasm_core_tests = add_mod_test(b, cfg, "src/wasm_core.zig", &.{
        .{ .name = "tiger_tla", .module = pub_mod },
        .{ .name = "tiger_tla_internal", .module = sdk_engine_mod },
    });
    const layers = add_layer_test_steps(b, cfg, run_exe_tests);
    const extras_desc = "Run leaf tooling, C-API, fuzzer, and WASM unit tests";
    const extras_step = b.step("test-extras", extras_desc);
    extras_step.dependOn(&layers.tools.step);
    extras_step.dependOn(&run_c_tests.step);
    extras_step.dependOn(&run_fuzz_tests.step);
    extras_step.dependOn(&run_wasm_tests.step);
    extras_step.dependOn(&run_wasm_core_tests.step);
    add_dst_concurrency_test(b, cfg);
    const test_step = b.step("test", "Run all unit tests");
    test_step.dependOn(&layers.all.step);
    test_step.dependOn(&run_exe_tests.step);
    test_step.dependOn(&run_c_tests.step);
    test_step.dependOn(&run_fuzz_tests.step);
    test_step.dependOn(&run_wasm_tests.step);
    test_step.dependOn(&run_wasm_core_tests.step);
    std.debug.assert(pkg_version.len > 0);
}

fn add_c_smoke(
    b: *std.Build,
    name: []const u8,
    src_path: []const u8,
    flags: []const []const u8,
    link_libcpp: bool,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    lib: *std.Build.Step.Compile,
) *std.Build.Step.Run {
    std.debug.assert(name.len > 0);
    std.debug.assert(src_path.len > 0);
    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .link_libcpp = link_libcpp,
    });
    mod.addIncludePath(b.path("include"));
    mod.addCSourceFile(.{ .file = b.path(src_path), .flags = flags });
    const smoke = b.addExecutable(.{ .name = name, .root_module = mod });
    smoke.root_module.linkLibrary(lib);
    return b.addRunArtifact(smoke);
}

fn add_zig_tool_exe(
    b: *std.Build,
    name: []const u8,
    src_path: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    pub_mod: *std.Build.Module,
) *std.Build.Step.Compile {
    std.debug.assert(name.len > 0);
    std.debug.assert(src_path.len > 0);
    return b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(src_path),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "tiger_tla", .module = pub_mod }},
        }),
    });
}

fn add_embed_targets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    pub_mod: *std.Build.Module,
    c_lib: *std.Build.Step.Compile,
    c_shared: *std.Build.Step.Compile,
) void {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const c11_flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror" };
    const c11_shared_flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-DTIGER_TLA_SHARED" };
    const cpp17_flags = &.{ "-std=c++17", "-Wall", "-Wextra", "-Werror" };

    const zig_smoke = add_zig_tool_exe(
        b,
        "embed_zig_smoke",
        "tools/embed_zig_smoke.zig",
        target,
        optimize,
        pub_mod,
    );
    const embed_step = b.step(
        "test-embed",
        "Run downstream Zig, C11 static/shared, C++17, and host-safety embedding tests",
    );
    embed_step.dependOn(&b.addRunArtifact(zig_smoke).step);
    embed_step.dependOn(&add_c_smoke(
        b,
        "embed_c_static_smoke",
        "tools/embed_c_smoke.c",
        c11_flags,
        false,
        target,
        optimize,
        c_lib,
    ).step);
    embed_step.dependOn(&add_c_smoke(
        b,
        "embed_c_shared_smoke",
        "tools/embed_c_smoke.c",
        c11_shared_flags,
        false,
        target,
        optimize,
        c_shared,
    ).step);
    embed_step.dependOn(&add_c_smoke(
        b,
        "embed_cpp_smoke",
        "tools/embed_cpp_smoke.cpp",
        cpp17_flags,
        true,
        target,
        optimize,
        c_lib,
    ).step);
    if (target.result.os.tag != .windows) {
        embed_step.dependOn(&add_c_smoke(
            b,
            "embed_host_safety",
            "tools/embed_host_safety.c",
            c11_shared_flags,
            false,
            target,
            optimize,
            c_shared,
        ).step);
    }
    add_embed_demos(b, target, optimize, pub_mod, embed_step);
}

fn add_embed_demos(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    pub_mod: *std.Build.Module,
    embed_step: *std.Build.Step,
) void {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const bench_exe = add_zig_tool_exe(
        b,
        "bench_embed_traces",
        "tools/bench_embed_traces.zig",
        target,
        optimize,
        pub_mod,
    );
    const install_bench = b.addInstallArtifact(bench_exe, .{});
    const run_bench = b.addRunArtifact(bench_exe);
    run_bench.step.dependOn(&install_bench.step);
    run_bench.addPassthruArgs();
    b.step(
        "bench-embed",
        "Run the 10,000-trace embedding benchmark (-- --ttla /path/to/ttla)",
    ).dependOn(&run_bench.step);

    const dst_exe = add_zig_tool_exe(
        b,
        "dst_sim_demo",
        "tools/dst_sim_demo.zig",
        target,
        optimize,
        pub_mod,
    );
    const run_dst_smoke = b.addRunArtifact(dst_exe);
    run_dst_smoke.addArgs(&.{ "--seeds", "25", "--steps", "8" });
    embed_step.dependOn(&run_dst_smoke.step);

    const install_dst = b.addInstallArtifact(dst_exe, .{});
    const run_dst = b.addRunArtifact(dst_exe);
    run_dst.step.dependOn(&install_dst.step);
    run_dst.addPassthruArgs();
    b.step(
        "dst-demo",
        "Run the live online TraceSession DST simulator demo (-- --seeds N --steps K)",
    ).dependOn(&run_dst.step);
}

fn add_wasm_targets(b: *std.Build, wasm_optimize: std.lang.Optimize) void {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
        .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}),
    });
    const wasm_eng = make_engine_mod(b, wasm_target, wasm_optimize, .{});
    const wasm_pub_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = wasm_target,
        .optimize = wasm_optimize,
        .imports = &.{
            .{ .name = "tiger_tla_internal", .module = wasm_eng },
        },
    });

    const wasm_exe = b.addExecutable(.{
        .name = "tiger-tla",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wasm.zig"),
            .target = wasm_target,
            .optimize = wasm_optimize,
            .strip = wasm_optimize != .debug,
            .imports = &.{
                .{ .name = "tiger_tla", .module = wasm_pub_mod },
                .{ .name = "tiger_tla_internal", .module = wasm_eng },
            },
        }),
    });
    wasm_exe.entry = .disabled;
    wasm_exe.rdynamic = true;
    const install_wasm = b.addInstallArtifact(wasm_exe, .{});
    const wasm_step = b.step("wasm", "Build wasm32-freestanding playground tiger-tla.wasm");
    wasm_step.dependOn(&install_wasm.step);

    const wasm_core_exe = b.addExecutable(.{
        .name = "tiger-tla-core",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wasm_core.zig"),
            .target = wasm_target,
            .optimize = wasm_optimize,
            .strip = wasm_optimize != .debug,
            .imports = &.{
                .{ .name = "tiger_tla", .module = wasm_pub_mod },
                .{ .name = "tiger_tla_internal", .module = wasm_eng },
            },
        }),
    });
    wasm_core_exe.entry = .disabled;
    wasm_core_exe.rdynamic = true;
    wasm_core_exe.export_table = true;
    wasm_core_exe.growable_table = true;
    const wasm_core_step = b.step(
        "wasm-core",
        "Build minimal zero-import checker tiger-tla-core.wasm + JS/TS wrapper",
    );
    wasm_core_step.dependOn(&b.addInstallArtifact(wasm_core_exe, .{}).step);
    for ([_][]const u8{ "tiger-tla-core.mjs", "tiger-tla-core.d.ts" }) |name| {
        const src = b.path(b.fmt("sdk/js/{s}", .{name}));
        wasm_core_step.dependOn(&b.addInstallFileWithDir(src, .bin, name).step);
    }
}

fn add_style_check(b: *std.Build) void {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const style_exe = b.addExecutable(.{
        .name = "style_check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/style_check.zig"),
            .target = b.graph.host,
            .optimize = .debug,
        }),
    });
    const run_style = b.addRunArtifact(style_exe);
    const fmt_check = b.addSystemCommand(&.{
        "zig",
        "fmt",
        "--check",
        "--exclude",
        "tools/lint/zig-pkg",
        "src",
        "tools",
        "build.zig",
    });
    const style_step = b.step(
        "style-check",
        "Enforce TigerStyle formatting, line, fn, and assert rules",
    );
    style_step.dependOn(&fmt_check.step);
    style_step.dependOn(&run_style.step);
}

fn add_host_tool_step(
    b: *std.Build,
    exe_name: []const u8,
    src_path: []const u8,
    step_name: []const u8,
    desc: []const u8,
    optimize: std.lang.Optimize,
) void {
    std.debug.assert(exe_name.len > 0);
    std.debug.assert(src_path.len > 0);
    const exe = b.addExecutable(.{
        .name = exe_name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(src_path),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    b.step(step_name, desc).dependOn(&run.step);
}

fn add_lint_mode_step(
    b: *std.Build,
    name: []const u8,
    desc: []const u8,
    mode: []const u8,
    extra: []const []const u8,
) void {
    std.debug.assert(name.len > 0);
    std.debug.assert(mode.len > 0);
    var argv: [7][]const u8 = undefined;
    argv[0] = "sh";
    argv[1] = "tools/lint/run.sh";
    argv[2] = "lint";
    argv[3] = "--mode";
    argv[4] = mode;
    var n: usize = 5;
    for (extra) |arg| {
        argv[n] = arg;
        n += 1;
    }
    const cmd = b.addSystemCommand(argv[0..n]);
    cmd.addPassthruArgs();
    b.step(name, desc).dependOn(&cmd.step);
}

fn add_lint_steps(b: *std.Build) void {
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    add_lint_mode_step(
        b,
        "lint",
        "Run fast pre-commit guardrails (zigmax, ast-grep, zlinter, zwanzig, jscpd)",
        "precommit",
        &.{"--staged"},
    );
    add_lint_mode_step(
        b,
        "lint-sweep",
        "Run full-repo wide lint & consolidation sweep",
        "sweep",
        &.{},
    );
    add_lint_mode_step(
        b,
        "lint-test",
        "Run negative/positive canary tests for all lint rules",
        "self-test",
        &.{},
    );
    add_lint_mode_step(
        b,
        "lint-fix",
        "Auto-fix mechanical lint warnings (ast-grep -U, zlinter --fix, zig fmt)",
        "fix",
        &.{},
    );

    add_host_tool_step(
        b,
        "check_version_sync",
        "tools/check_version_sync.zig",
        "check-versions",
        "Verify all manifests, skills, server.json, and action.yml match",
        .debug,
    );
    add_host_tool_step(
        b,
        "gen_homebrew_formula",
        "tools/gen_homebrew_formula.zig",
        "gen-formula",
        "Generate Homebrew formula, flake.nix, and release checksum manifests",
        .debug,
    );
    add_host_tool_step(
        b,
        "sync_release_assets",
        "tools/sync_release_assets.zig",
        "sync-release-assets",
        "Sync docs/stats.json from BENCHMARKS.md",
        .debug,
    );
    add_host_tool_step(
        b,
        "perf_gate",
        "tools/perf_gate/main.zig",
        "perf-gate",
        "Run anti-regression perf gates (-- --tier canary|gpu|scale|arena|wild|dst-sentinel)",
        .safe,
    );
    std.debug.assert(pkg_version.len > 0);
}

fn attach_metal_bridge(
    b: *std.Build,
    mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
) void {
    std.debug.assert(mod.resolved_target == null or mod.resolved_target.?.result.os.tag == .macos);
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    mod.link_libc = true;
    if (!target.query.isNative() and b.graph.host.result.os.tag == .macos) {
        const sdk = std.mem.trim(u8, b.run(&.{ "xcrun", "--show-sdk-path" }), " \r\n\t");
        if (sdk.len > 0) {
            mod.addSystemFrameworkPath(.{
                .cwd_relative = b.pathJoin(&.{ sdk, "System/Library/Frameworks" }),
            });
            mod.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "usr/include" }) });
            mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "usr/lib" }) });
        }
    }
    mod.addIncludePath(b.path("include"));
    mod.addCSourceFile(.{
        .file = b.path("src/metal_host.m"),
        .flags = &.{ "-fobjc-arc", "-Wall", "-Wextra" },
    });
    mod.linkFramework("Metal", .{});
    mod.linkFramework("Foundation", .{});
}

fn attach_cli_skill_imports(b: *std.Build, mod: *std.Build.Module) void {
    std.debug.assert(pkg_version.len > 0);
    std.debug.assert(b.graph.host.result.os.tag != .freestanding);
    const opts = b.addOptions();
    opts.addOption([]const u8, "version", pkg_version);
    mod.addOptions("build_options", opts);
    mod.addAnonymousImport("skill_root", .{
        .root_source_file = b.path("skills/tiger-tla/SKILL.md"),
    });
    const guides = [_]struct { name: []const u8, path: []const u8 }{
        .{ .name = "skill_guide_model", .path = "skills/tiger-tla/references/model.md" },
        .{ .name = "skill_guide_evidence", .path = "skills/tiger-tla/references/evidence.md" },
        .{ .name = "skill_guide_diagnose", .path = "skills/tiger-tla/references/diagnose.md" },
        .{ .name = "skill_guide_rewrite", .path = "skills/tiger-tla/references/rewrite.md" },
        .{ .name = "skill_guide_reduce", .path = "skills/tiger-tla/references/reduce.md" },
        .{ .name = "skill_guide_prove", .path = "skills/tiger-tla/references/prove.md" },
        .{ .name = "skill_guide_progress", .path = "skills/tiger-tla/references/progress.md" },
        .{ .name = "skill_guide_trace", .path = "skills/tiger-tla/references/trace.md" },
        .{ .name = "skill_guide_hunt", .path = "skills/tiger-tla/references/hunt.md" },
    };
    for (guides) |g| {
        mod.addAnonymousImport(g.name, .{ .root_source_file = b.path(g.path) });
    }
}
