const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const Parser = @import("parser.zig").Parser;
const parser_types = @import("parser_types.zig");

const none = ast.invalid_id;
const Range = ast.RangeSlice;

const Module = parser_types.Module;
const unit_keywords = parser_types.unit_keywords;
const is_theorem = parser_types.is_theorem;

pub fn module(self: *Parser) !ast.ModuleId {
    assert(self.pos == 0);
    assert(self.module_name == none);
    var modules: std.ArrayList(Module) = .empty;
    defer modules.deinit(self.scratch);
    var root: ast.ModuleId = none;
    while (true) {
        if (modules.items.len == 0) {
            if (root != none and (self.imports == null or self.peek(0).kind == .eof)) {
                return root;
            }
            try modules.append(self.scratch, try self.module_header());
        }
        const active = &modules.items[modules.items.len - 1];
        self.module_name = active.name;
        const token = self.peek(0);
        switch (token.kind) {
            .sep => {
                if (self.peek(1).is("MODULE")) {
                    try modules.append(self.scratch, try self.module_header());
                } else {
                    _ = self.next();
                }
            },
            .end => {
                _ = self.next();
                const id = try self.finish_module(active);
                _ = modules.pop();
                if (modules.items.len == 0) {
                    if (root == none) root = id;
                } else {
                    const enclosing = &modules.items[modules.items.len - 1];
                    try enclosing.submodules.append(self.scratch, id);
                }
            },
            .eof => return error.UnterminatedModule,
            else => {
                const first_inst: u32 = @intCast(self.store.insts.items.len);
                try self.module_unit(active);
                if (self.imports != null) {
                    for (self.store.insts.items[first_inst..]) |inst| {
                        try active.imports.append(self.scratch, inst.module_name);
                    }
                }
            },
        }
    }
}

pub fn module_header(self: *Parser) !Module {
    assert(self.frames.items.len == 0);
    assert(self.pos < self.tokens.len);
    const hdr = self.peek(0);
    if (hdr.kind != .sep) return error.ExpectedModuleHeader;
    _ = self.next();
    try self.expect("MODULE");
    const name_id = try self.name(false);
    if (self.peek(0).kind != .sep) return error.ExpectedModuleHeader;
    _ = self.next();
    const extends = if (self.eat("EXTENDS")) try self.name_list(true) else Range{};
    return .{
        .name = name_id,
        .start_pos = (@as(u64, hdr.line) << 32) | hdr.col,
        .extends = extends,
    };
}

pub fn module_unit(self: *Parser, active: *Module) !void {
    const token = self.peek(0);
    assert(active.name == self.module_name);
    assert(token.kind != .eof);
    if (token.is("VARIABLE") or token.is("VARIABLES")) {
        _ = self.next();
        try self.collect_var_names(&active.variables, &active.var_pos);
    } else if (token.is("RECURSIVE")) {
        _ = self.next();
        try self.declarations(&active.recursive);
    } else if (token.is("CONSTANT") or token.is("CONSTANTS")) {
        _ = self.next();
        try self.constant_declarations(&active.constants);
    } else if (token.is("ASSUME") or token.is("ASSUMPTION") or token.is("AXIOM") or
        is_theorem(token))
    {
        try self.statement(active, is_theorem(token));
    } else if (token.is("USE") or token.is("HIDE")) {
        const is_hide = token.is("HIDE");
        _ = self.next();
        if (is_hide) {
            try self.validate_hide_facts();
        } else {
            try self.collect_use_defs(active);
        }
        self.skip_proof();
    } else {
        const result = try self.run(.{ .definition_start = {} });
        try self.add_unit(&active.defs, &active.insts, result);
    }
}

pub fn statement(self: *Parser, active: *Module, theorem: bool) !void {
    const start = self.pos;
    const token = self.next();
    assert(self.module_name == active.name);
    assert(token.kind == .keyword);
    const name_id = if (self.peek(0).kind == .ident and self.peek(1).is("==")) blk: {
        const id = try self.name(false);
        try self.expect("==");
        break :blk id;
    } else none;
    if (theorem and self.peek(0).is("ASSUME")) {
        self.skip_sequent_theorem();
        if (name_id != none) {
            const id = try self.store.add_def(self.gpa, .{
                .name = name_id,
                .params = .{},
                .body = none,
                .is_local = false,
                .is_recursive = false,
                .is_statement = true,
                .is_theorem = true,
                .is_sequent = true,
                .inst_id = none,
                .loc = self.loc(start),
            });
            try active.defs.append(self.scratch, id);
        }
        return;
    }
    const body = (try self.run(.{ .expr = .{} })).node;
    assert(body < self.store.nodes.items.len);
    // Named assumptions and theorems are 0-arity definitions later expressions may cite.
    if (name_id != none) {
        const id = try self.store.add_def(self.gpa, .{
            .name = name_id,
            .params = .{},
            .body = body,
            .is_local = false,
            .is_recursive = false,
            .is_statement = true,
            .is_theorem = theorem,
            .inst_id = none,
            .loc = self.loc(start),
        });
        try active.defs.append(self.scratch, id);
    }
    if (!theorem) {
        try active.assumes.append(self.scratch, .{
            .name = name_id,
            .body = body,
            .is_axiom = token.is("AXIOM"),
            .loc = self.loc(start),
        });
        return;
    }
    const proof = self.peek(0);
    if (proof.kind == .step or proof.is("PROOF") or proof.is("BY") or
        proof.is("OBVIOUS") or proof.is("OMITTED"))
    {
        self.skip_proof();
    }
}

/// Skips `ASSUME ... PROVE ... [proof]` in TLAPS-style theorems; TLC ignores theorems.
pub fn skip_sequent_theorem(self: *Parser) void {
    assert(self.frames.items.len == 0);
    assert(self.peek(0).is("ASSUME"));
    var depth: u32 = 0;
    while (true) {
        const token = self.peek(0);
        if (token.kind == .eof or token.kind == .end or token.kind == .sep) return;
        if (token.is("ASSUME")) {
            _ = self.next();
            depth += 1;
        } else if (token.is("PROVE")) {
            _ = self.next();
            assert(depth > 0);
            depth -= 1;
            if (depth == 0) break;
        } else if (self.pairs[self.pos] != none) {
            self.pos = self.pairs[self.pos] + 1;
        } else {
            _ = self.next();
        }
    }
    assert(depth == 0);
    self.skip_proof();
}

/// Proofs have no entries in the model-checking AST. A proof (or the `PROVE` formula before
/// it) ends at the next module unit: a unit keyword or a definition outside every `LET` and,
/// once a step `<n>` has been seen, at or left of that step's column (definitions after
/// `DEFINE` and `ASSUME`/`USE` inside steps sit right of their step).
pub fn skip_proof(self: *Parser) void {
    assert(self.frames.items.len == 0);
    assert(self.module_name != none);
    var step_col: u32 = 0;
    var lets: u32 = 0;
    while (self.pos < self.tokens.len) {
        const token = self.peek(0);
        if (token.kind == .eof or token.kind == .end or token.kind == .sep) return;
        if (token.kind == .step) {
            step_col = if (step_col == 0) token.col else @min(step_col, token.col);
        } else if (token.is("LET")) {
            lets += 1;
        } else if (token.is("IN") and lets > 0) {
            lets -= 1;
        } else if (lets == 0 and (step_col == 0 or token.col <= step_col) and
            ((token.kind == .keyword and unit_keywords.has(token.text)) or
                self.looks_like_definition())) return;
        const pair = self.pairs[self.pos];
        if (pair != none) {
            self.pos = pair + 1;
        } else {
            _ = self.next();
        }
    }
}

/// SANY allows only theorem, assumption, step, or MODULE names as facts in HIDE.
pub fn collect_use_defs(self: *Parser, active: *Module) !void {
    assert(self.frames.items.len == 0);
    assert(self.module_name == active.name);
    if (!self.eat("DEF") and !self.eat("DEFS")) return;
    while (self.pos < self.tokens.len) {
        const tok = self.peek(0);
        if (tok.kind != .ident) return;
        _ = self.next();
        if (self.peek(0).is("!")) {
            while (self.eat("!")) {
                if (self.pos < self.tokens.len) _ = self.next();
            }
        } else {
            const sid = try self.pool.intern(self.gpa, tok.text);
            try active.use_defs.append(self.scratch, sid);
        }
        if (!self.eat(",")) return;
    }
}

pub fn validate_hide_facts(self: *Parser) !void {
    assert(self.frames.items.len == 0);
    assert(self.module_name != none);
    while (self.pos < self.tokens.len) {
        const tok = self.peek(0);
        if (tok.kind == .eof or tok.kind == .end or tok.kind == .sep) return;
        if (tok.is("DEF") or tok.is("DEFS")) return;
        if (tok.kind == .keyword and unit_keywords.has(tok.text)) return;
        if (self.looks_like_definition()) return;
        if (self.eat("MODULE")) {
            if (self.peek(0).kind != .ident) return error.InvalidHideFact;
            _ = self.next();
        } else if (tok.kind == .ident or tok.kind == .step) {
            _ = self.next();
            while (self.eat("!")) {
                if (self.peek(0).kind != .ident and self.peek(0).kind != .integer and
                    !self.peek(0).is(":")) return error.InvalidHideFact;
                _ = self.next();
            }
        } else {
            return error.InvalidHideFact;
        }
        if (!self.eat(",")) return;
    }
}

pub fn finish_module(self: *Parser, active: *Module) !ast.ModuleId {
    assert(self.module_name == active.name);
    assert(self.frames.items.len == 0);
    defer active.imports.deinit(self.scratch);
    defer active.variables.deinit(self.scratch);
    defer active.var_pos.deinit(self.scratch);
    defer active.constants.deinit(self.scratch);
    defer active.defs.deinit(self.scratch);
    defer active.insts.deinit(self.scratch);
    defer active.assumes.deinit(self.scratch);
    defer active.submodules.deinit(self.scratch);
    defer active.use_defs.deinit(self.scratch);
    defer active.recursive.deinit(self.scratch);
    self.mark_recursive(active.defs.items, active.recursive.items);
    if (self.imports) |imports| {
        const start: u32 = @intCast(imports.names.items.len);
        const extends = ast.AstStore.get_slice(ast.StrId, &self.store.str_ids, active.extends);
        try imports.names.appendSlice(imports.allocator, extends);
        try imports.names.appendSlice(imports.allocator, active.imports.items);
        const end: u32 = @intCast(imports.names.items.len);
        try imports.modules.append(imports.allocator, .{ .start = start, .len = end - start });
    }
    const id = try self.store.add_module(self.gpa, .{
        .name = active.name,
        .start_pos = active.start_pos,
        .extends = active.extends,
        .variables = try self.slice(ast.StrId, &self.store.str_ids, active.variables.items),
        .var_pos = try self.slice(u64, &self.store.var_pos, active.var_pos.items),
        .constants = try self.slice(ast.Param, &self.store.params, active.constants.items),
        .defs = try self.slice(ast.DefId, &self.store.def_ids, active.defs.items),
        .insts = try self.slice(ast.InstId, &self.store.inst_ids, active.insts.items),
        .assumes = try self.slice(ast.AssumeDecl, &self.store.assumes, active.assumes.items),
        .submodules = try self.slice(
            ast.ModuleId,
            &self.store.module_ids,
            active.submodules.items,
        ),
        .use_defs = try self.slice(ast.StrId, &self.store.str_ids, active.use_defs.items),
    });
    for (active.submodules.items) |child| {
        assert(child < id);
        self.store.modules.items[child].parent_module = id;
    }
    return id;
}
