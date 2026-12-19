//! TigerStyle lint toolchain: zlinter plus custom TigerStyle AST rules.
//!
//! Steps (run from `tools/lint/`):
//!   zig build test             canary tests of the custom rules
//!   zig build lint-precommit   fast gate: rules that must stay at zero hits
//!   zig build lint-sweep       precommit rules plus the legacy-backlog sweep
//!   zig build install-linters  install zig-out/bin/zlinter-{precommit,sweep}
//!
//! Both lint steps run with the repo root as cwd and forward `-- <args>` to
//! zlinter (`--include`, `--filter`, `--format json`, ...). The installed
//! binaries need `--zig_exe` and `--zig_lib_directory`; see `run.sh`.

const Mode = enum { precommit, sweep };

const tiger_rules = [_][]const u8{
    "tiger_line_length",
    "tiger_fn_length",
    "tiger_file_length",
    "tiger_max_nesting",
    "tiger_no_recursion",
    "tiger_assert_density",
    "tiger_disable_guard",
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const zlinter_dep = b.dependency("zlinter", .{
        .target = target,
        .optimize = optimize,
    });
    const zlinter_fast = b.dependency("zlinter", .{
        .target = target,
        .optimize = .ReleaseFast,
    });
    addTestStep(b, target, optimize, zlinter_dep);

    const install_all = b.step(
        "install-linters",
        "Install zig-out/bin/zlinter-{precommit,sweep}, ast-clones, and tiger-lint",
    );
    inline for (.{ Mode.precommit, Mode.sweep }) |mode| {
        const run = addLinter(b, mode);
        const lint_step = b.step(
            "lint-" ++ @tagName(mode),
            "Run the " ++ @tagName(mode) ++ " lint rule set from the repo root",
        );
        lint_step.dependOn(&run.step);

        const compile = run.argv.items[0].artifact.artifact;
        const install = b.addInstallArtifact(compile, .{
            .dest_sub_path = "zlinter-" ++ @tagName(mode),
        });
        install_all.dependOn(&install.step);
        b.getInstallStep().dependOn(&install.step);
    }

    const ast_clones_mod = b.createModule(.{
        .root_source_file = b.path("ast_clones.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "zlinter", .module = zlinter_fast.module("zlinter") }},
    });
    const ast_clones_exe = b.addExecutable(.{
        .name = "ast-clones",
        .root_module = ast_clones_mod,
    });
    const install_clones = b.addInstallArtifact(ast_clones_exe, .{});
    install_all.dependOn(&install_clones.step);
    b.getInstallStep().dependOn(&install_clones.step);
    const run_clones = b.addRunArtifact(ast_clones_exe);
    run_clones.setCwd(b.path("../.."));
    run_clones.addPassthruArgs();
    run_clones.has_side_effects = true;
    b.step("ast-clones", "Run native Zig AST Type-3 function-clone detector")
        .dependOn(&run_clones.step);

    const runner_mod = b.createModule(.{
        .root_source_file = b.path("runner/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
    });
    const runner_exe = b.addExecutable(.{
        .name = "tiger-lint",
        .root_module = runner_mod,
    });
    const install_runner = b.addInstallArtifact(runner_exe, .{});
    install_all.dependOn(&install_runner.step);
    b.getInstallStep().dependOn(&install_runner.step);
}

/// One test binary per rule file so a failing rule is named in the output.
fn addTestStep(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.OptimizeMode,
    zlinter_dep: *std.Build.Dependency,
) void {
    const test_step = b.step("test", "Run the TigerStyle custom rule and ast-clones tests");
    for (tiger_rules) |name| {
        const module = b.createModule(.{
            .root_source_file = b.path(b.fmt("rules/{s}.zig", .{name})),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "zlinter", .module = zlinter_dep.module("zlinter") }},
        });
        const rule_test = b.addTest(.{ .name = name, .root_module = module });
        test_step.dependOn(&b.addRunArtifact(rule_test).step);
    }
    const clones_test_mod = b.createModule(.{
        .root_source_file = b.path("ast_clones.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zlinter", .module = zlinter_dep.module("zlinter") }},
    });
    const clones_test = b.addTest(.{ .name = "ast_clones", .root_module = clones_test_mod });
    test_step.dependOn(&b.addRunArtifact(clones_test).step);

    const runner_test_mod = b.createModule(.{
        .root_source_file = b.path("runner/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    const runner_test = b.addTest(.{ .name = "tiger_lint", .root_module = runner_test_mod });
    test_step.dependOn(&b.addRunArtifact(runner_test).step);
}

/// Builds the zlinter run step for `mode`, cwd pinned to the repo root.
fn addLinter(b: *std.Build, mode: Mode) *std.Build.Step.Run {
    var builder = zlinter.builder(b, .{ .optimize = .ReleaseFast });
    addPrecommitRules(&builder);
    addTigerRules(&builder, mode);
    if (mode == .sweep) addSweepRules(&builder);

    builder.addPaths(.{
        .include_dirs = &.{ b.path("../../src"), b.path("../../tools") },
        .include_files = &.{b.path("../../build.zig")},
        .exclude_dirs = &.{b.path("../../tools/lint")},
    });

    const run = builder.build().cast(std.Build.Step.Run).?;
    run.setCwd(b.path("../.."));
    std.debug.assert(run.argv.items[0] == .artifact);
    run.has_side_effects = true; // always re-lint, never replay a cached pass
    return run;
}

/// Built-in rules that must stay at zero hits on the cleaned repo.
fn addPrecommitRules(builder: anytype) void {
    builder.addRule(.{ .builtin = .require_fmt }, .{ .severity = .@"error" });
    builder.addRule(.{ .builtin = .file_naming }, .{});
    builder.addRule(.{ .builtin = .no_comment_out_code }, .{ .severity = .@"error" });
    builder.addRule(.{ .builtin = .no_literal_only_bool_expression }, .{
        .severity = .@"error",
    });
    builder.addRule(.{ .builtin = .no_todo }, .{ .severity = .@"error" });
    builder.addRule(.{ .builtin = .switch_case_ordering }, .{
        .else_is_last = .@"error",
    });
    builder.addRule(.{ .builtin = .no_unused }, .{
        .container_declaration = .@"error",
    });
    builder.addRule(.{ .builtin = .field_naming }, .{
        .error_field_min_len = .off,
        .enum_field_min_len = .off,
        .struct_field_min_len = .off,
        .union_field_min_len = .off,
        .struct_field_that_is_fn = .{ .@"error" = .snake_case },
    });
    builder.addRule(.{ .builtin = .no_hidden_allocations }, .{
        .severity = .@"error",
    });
    builder.addRule(.{ .builtin = .no_redundant_comptime }, .{
        .severity = .@"error",
    });
}

/// The seven custom TigerStyle AST rules (all of them gate pre-commit).
fn addTigerRules(builder: anytype, mode: Mode) void {
    inline for (tiger_rules) |name| {
        if (comptime std.mem.eql(u8, name, "tiger_assert_density")) continue;
        builder.addRule(.{ .custom = .{
            .name = name,
            .path = "rules/" ++ name ++ ".zig",
        } }, .{});
    }
    // Tautological asserts always fail; the per-fn minimum only informs.
    const density_path = "rules/tiger_assert_density.zig";
    switch (mode) {
        .precommit => builder.addRule(
            .{ .custom = .{ .name = "tiger_assert_density", .path = density_path } },
            .{ .per_fn_min = .off },
        ),
        .sweep => builder.addRule(
            .{ .custom = .{ .name = "tiger_assert_density", .path = density_path } },
            .{ .per_fn_min = .{ .warning = .{ .len = 2 } } },
        ),
    }
}

/// Legacy-backlog built-ins: reported as warnings, never fail the gate.
fn addSweepRules(builder: anytype) void {
    inline for (.{
        .no_global_vars,
        .no_orelse_unreachable,
        .no_panic,
        .no_inferred_error_unions,
        .require_exhaustive_enum_switch,
        .no_deprecated,
        .require_labeled_continue,
        .import_ordering,
    }) |rule| {
        builder.addRule(.{ .builtin = rule }, .{ .severity = .warning });
    }
    builder.addRule(.{ .builtin = .no_unsafe_undefined }, .{});
    builder.addRule(.{ .builtin = .no_swallow_error }, .{
        .detect_catch_unreachable = .off,
    });
    builder.addRule(.{ .builtin = .require_braces }, .{});
    builder.addRule(.{ .builtin = .max_positional_args }, .{
        .severity = .warning,
        .max = 8,
    });
    builder.addRule(.{ .builtin = .no_empty_block }, .{
        .if_block = .warning,
        .if_else_block = .warning,
        .for_block = .warning,
        .for_else_block = .warning,
        .defer_block = .warning,
        .errdefer_block = .warning,
        .fn_decl_block = .warning,
        .test_block = .warning,
        .comptime_block = .warning,
    });
}

const std = @import("std");
const zlinter = @import("zlinter");
