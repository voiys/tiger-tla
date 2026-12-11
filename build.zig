const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(
        std.builtin.OptimizeMode,
        "optimize",
        "Prioritize performance, safety, or binary size (default: ReleaseSafe)",
    ) orelse .ReleaseSafe;
    const strip = b.option(
        bool,
        "strip",
        "Strip debug info from the CLI binary (keeps ReleaseSafe checks; default: non-Debug)",
    ) orelse (optimize != .Debug);
    const enable_metal = b.option(
        bool,
        "metal",
        "Link Apple Silicon Metal.framework runtime bridge on macOS",
    ) orelse (target.result.os.tag == .macos and b.graph.host.result.os.tag == .macos);

    const link_metal = enable_metal and target.result.os.tag == .macos;
    const build_opts = b.addOptions();
    build_opts.addOption(bool, "enable_metal", link_metal);

    const lib_mod = b.addModule("tiger_tla", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    lib_mod.addOptions("build_options", build_opts);
    if (link_metal) {
        attach_metal_bridge(b, lib_mod, target);
    }

    const exe = b.addExecutable(.{
        .name = "ttla",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{
                .{ .name = "tiger_tla", .module = lib_mod },
            },
        }),
    });
    const install_exe = b.addInstallArtifact(exe, .{});
    b.getInstallStep().dependOn(&install_exe.step);

    const c_lib = b.addLibrary(.{
        .name = "tiger_tla",
        .linkage = .static,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/c_api.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "tiger_tla", .module = lib_mod },
            },
        }),
    });
    c_lib.bundle_compiler_rt = true;
    c_lib.installHeader(b.path("include/tiger_tla.h"), "tiger_tla.h");
    const install_sdk = b.addInstallArtifact(c_lib, .{});

    const sdk_step = b.step("sdk", "Build and install libtiger_tla.a and tiger_tla.h");
    sdk_step.dependOn(&install_sdk.step);

    const dist_step = b.step("dist", "Build and install ttla CLI and C SDK");
    dist_step.dependOn(&install_exe.step);
    dist_step.dependOn(&install_sdk.step);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(&install_exe.step);
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }
    const run_step = b.step("run", "Run ttla (tiger-tla)");
    run_step.dependOn(&run_cmd.step);

    const lib_tests = b.addTest(.{
        .root_module = lib_mod,
    });
    const run_lib_tests = b.addRunArtifact(lib_tests);

    const exe_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "tiger_tla", .module = lib_mod },
            },
        }),
    });
    const run_exe_tests = b.addRunArtifact(exe_tests);

    const c_tests = b.addTest(.{
        .root_module = c_lib.root_module,
    });
    const run_c_tests = b.addRunArtifact(c_tests);

    const fuzz_exe = b.addExecutable(.{
        .name = "fuzzer",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/fuzzer.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "tiger_tla", .module = lib_mod },
            },
        }),
    });
    const run_fuzz = b.addRunArtifact(fuzz_exe);
    if (b.args) |args| {
        run_fuzz.addArgs(args);
    }
    const fuzz_step = b.step(
        "fuzz",
        "Run the differential fuzzer (-- --seed N --iters M --tlc /abs/path/to/tlc)",
    );
    fuzz_step.dependOn(&run_fuzz.step);

    const fuzz_tests = b.addTest(.{
        .root_module = fuzz_exe.root_module,
    });
    const run_fuzz_tests = b.addRunArtifact(fuzz_tests);

    const wasm_host_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wasm.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_wasm_tests = b.addRunArtifact(wasm_host_tests);

    const test_step = b.step("test", "Run all unit tests");
    test_step.dependOn(&run_lib_tests.step);
    test_step.dependOn(&run_exe_tests.step);
    test_step.dependOn(&run_c_tests.step);
    test_step.dependOn(&run_fuzz_tests.step);
    test_step.dependOn(&run_wasm_tests.step);

    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
    });
    const wasm_exe = b.addExecutable(.{
        .name = "tiger-tla",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/wasm.zig"),
            .target = wasm_target,
            .optimize = .ReleaseSmall,
            .strip = true,
        }),
    });
    wasm_exe.entry = .disabled;
    wasm_exe.rdynamic = true;
    const install_wasm = b.addInstallArtifact(wasm_exe, .{});
    const wasm_step = b.step("wasm", "Build wasm32-freestanding tiger-tla.wasm");
    wasm_step.dependOn(&install_wasm.step);

    const style_exe = b.addExecutable(.{
        .name = "style_check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/style_check.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
        }),
    });
    const run_style = b.addRunArtifact(style_exe);
    const fmt_check = b.addSystemCommand(&.{ "zig", "fmt", "--check", "src", "tools", "build.zig" });
    const style_step = b.step("style-check", "Enforce TigerStyle formatting, line, fn, and assert rules");
    style_step.dependOn(&fmt_check.step);
    style_step.dependOn(&run_style.step);
}

fn attach_metal_bridge(b: *std.Build, mod: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    std.debug.assert(mod.resolved_target == null or mod.resolved_target.?.result.os.tag == .macos);
    std.debug.assert(b.install_prefix.len > 0);
    mod.link_libc = true;
    if (!target.query.isNative() and b.graph.host.result.os.tag == .macos) {
        const sdk = std.mem.trim(u8, b.run(&.{ "xcrun", "--show-sdk-path" }), " \r\n\t");
        if (sdk.len > 0) {
            mod.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "System/Library/Frameworks" }) });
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
