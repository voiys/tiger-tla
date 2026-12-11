//! Pure-Zig LSP 3.17 server core shared identically by native `tiger-tla lsp` (stdio) and
//! zero-import WASM (`wasm_lsp_handle`).
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const lsp_an = @import("lsp_analyze.zig");
const lsp_cat = @import("lsp_catalog.zig");
const lsp_feat = @import("lsp_features.zig");
const lsp_text = @import("lsp_text.zig");

const Position = lsp_text.Position;
const Range = lsp_text.Range;
const DocView = lsp_feat.DocView;

pub const server_version = "0.11.0";
const max_rpc_bytes: usize = 16 * 1024 * 1024;

pub const Document = struct {
    uri: []u8,
    text: std.ArrayList(u8) = .empty,
    version: i64 = 0,
    is_cfg: bool = false,
    analysis: lsp_an.DocAnalysis,

    fn create(
        gpa: std.mem.Allocator,
        uri: []const u8,
        text: []const u8,
        version: i64,
        is_cfg: bool,
    ) !*Document {
        assert(uri.len > 0);
        assert(text.len <= lsp_text.max_doc_bytes);
        const doc = try gpa.create(Document);
        errdefer gpa.destroy(doc);
        const owned_uri = try gpa.dupe(u8, uri);
        errdefer gpa.free(owned_uri);
        doc.* = .{
            .uri = owned_uri,
            .version = version,
            .is_cfg = is_cfg,
            .analysis = lsp_an.DocAnalysis.init(gpa),
        };
        errdefer doc.analysis.deinit();
        errdefer doc.text.deinit(gpa);
        try doc.text.appendSlice(gpa, text);
        return doc;
    }

    fn destroy(self: *Document, gpa: std.mem.Allocator) void {
        assert(self.uri.len > 0);
        assert(self.text.items.len <= lsp_text.max_doc_bytes);
        self.analysis.deinit();
        self.text.deinit(gpa);
        gpa.free(self.uri);
        gpa.destroy(self);
    }

    pub fn view(self: *const Document) DocView {
        assert(self.uri.len > 0);
        assert(self.text.items.len <= lsp_text.max_doc_bytes);
        return .{ .uri = self.uri, .text = self.text.items, .analysis = &self.analysis };
    }
};

pub const Server = struct {
    gpa: std.mem.Allocator,
    docs: std.StringHashMapUnmanaged(*Document) = .empty,
    catalog: lsp_cat.ModuleCatalog,
    initialized: bool = false,
    shutdown_requested: bool = false,
    exit_requested: bool = false,

    pub fn init(gpa: std.mem.Allocator) Server {
        assert(max_rpc_bytes >= lsp_text.max_doc_bytes);
        assert(server_version.len > 0);
        return .{
            .gpa = gpa,
            .catalog = lsp_cat.ModuleCatalog.init(gpa),
        };
    }

    pub fn deinit(self: *Server) void {
        assert(self.docs.count() <= 100_000);
        var it = self.docs.valueIterator();
        while (it.next()) |doc_ptr| doc_ptr.*.destroy(self.gpa);
        self.docs.deinit(self.gpa);
        self.docs = .empty;
        self.catalog.deinit();
        assert(self.docs.count() == 0);
    }

    /// Handles one JSON-RPC 2.0 message and appends 0 or more serialized outgoing JSON-RPC
    /// messages (responses and/or `publishDiagnostics` notifications) to `out_msgs`.
    pub fn handle_json(
        self: *Server,
        raw_input: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(raw_input.len <= max_rpc_bytes);
        assert(out_msgs.items.len <= 1024);
        const body = strip_content_length(raw_input);
        var parsed = std.json.parseFromSlice(std.json.Value, self.gpa, body, .{}) catch {
            try self.push_error(null, -32700, "Parse error", out_msgs);
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            try self.push_error(null, -32600, "Invalid Request", out_msgs);
            return;
        }
        const obj = parsed.value.object;
        const id = obj.get("id");
        const method_val = obj.get("method") orelse {
            if (id != null) try self.push_error(id, -32600, "Missing method", out_msgs);
            return;
        };
        if (method_val != .string or method_val.string.len == 0) {
            try self.push_error(id, -32600, "Invalid method", out_msgs);
            return;
        }
        const params = obj.get("params");
        try self.dispatch(id, method_val.string, params, out_msgs);
    }

    /// Handles one JSON-RPC 2.0 message and returns a JSON array of outgoing messages `[...]`.
    pub fn handle_batch_json(self: *Server, raw_input: []const u8) ![]u8 {
        assert(raw_input.len <= max_rpc_bytes);
        var msgs: std.ArrayList([]u8) = .empty;
        defer {
            for (msgs.items) |m| self.gpa.free(m);
            msgs.deinit(self.gpa);
        }
        try self.handle_json(raw_input, &msgs);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        try buf.append(self.gpa, '[');
        for (msgs.items, 0..) |m, i| {
            if (i > 0) try buf.append(self.gpa, ',');
            try buf.appendSlice(self.gpa, m);
        }
        try buf.append(self.gpa, ']');
        assert(buf.items.len >= 2);
        return buf.toOwnedSlice(self.gpa);
    }

    fn dispatch(
        self: *Server,
        id: ?std.json.Value,
        method: []const u8,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(method.len > 0);
        assert(out_msgs.items.len <= 1024);
        if (std.mem.eql(u8, method, "initialize")) {
            self.initialized = true;
            try self.push_initialize_result(id, out_msgs);
        } else if (std.mem.eql(u8, method, "initialized") or
            std.mem.eql(u8, method, "$/cancelRequest") or
            std.mem.eql(u8, method, "$/setTrace"))
        {
            return;
        } else if (std.mem.eql(u8, method, "shutdown")) {
            self.shutdown_requested = true;
            try self.push_result(id, "null", out_msgs);
        } else if (std.mem.eql(u8, method, "exit")) {
            self.exit_requested = true;
        } else if (std.mem.eql(u8, method, "textDocument/didOpen")) {
            try self.on_did_open(params, out_msgs);
        } else if (std.mem.eql(u8, method, "textDocument/didChange")) {
            try self.on_did_change(params, out_msgs);
        } else if (std.mem.eql(u8, method, "textDocument/didClose")) {
            try self.on_did_close(params, out_msgs);
        } else if (std.mem.eql(u8, method, "textDocument/didSave")) {
            try self.on_did_save(params, out_msgs);
        } else {
            try self.dispatch_feature(id, method, params, out_msgs);
        }
    }

    fn dispatch_feature(
        self: *Server,
        id: ?std.json.Value,
        method: []const u8,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(method.len > 0);
        assert(out_msgs.items.len <= 1024);
        if (std.mem.eql(u8, method, "textDocument/semanticTokens/full")) {
            try self.on_semantic_tokens(id, params, out_msgs);
        } else if (std.mem.eql(u8, method, "textDocument/completion")) {
            try self.on_completion(id, params, out_msgs);
        } else if (std.mem.eql(u8, method, "textDocument/hover")) {
            try self.on_hover(id, params, out_msgs);
        } else if (std.mem.eql(u8, method, "textDocument/definition")) {
            try self.on_definition(id, params, out_msgs);
        } else if (std.mem.eql(u8, method, "textDocument/references")) {
            try self.on_references(id, params, out_msgs);
        } else if (std.mem.eql(u8, method, "textDocument/documentSymbol")) {
            try self.on_document_symbol(id, params, out_msgs);
        } else if (std.mem.eql(u8, method, "textDocument/signatureHelp")) {
            try self.on_signature_help(id, params, out_msgs);
        } else if (std.mem.eql(u8, method, "textDocument/codeAction")) {
            try self.on_code_action(id, params, out_msgs);
        } else if (id != null) {
            try self.push_error(id, -32601, "Method not found", out_msgs);
        }
    }

    fn push_initialize_result(
        self: *Server,
        id: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(self.initialized);
        assert(out_msgs.items.len <= 1024);
        const body =
            "{\"capabilities\":{" ++
            "\"positionEncoding\":\"utf-16\"," ++
            "\"textDocumentSync\":{\"openClose\":true,\"change\":2,\"save\":true}," ++
            "\"semanticTokensProvider\":{\"legend\":{\"tokenTypes\":" ++
            lsp_feat.legend_types_json ++
            ",\"tokenModifiers\":" ++ lsp_feat.legend_mods_json ++
            "},\"full\":true}," ++
            "\"completionProvider\":{\"triggerCharacters\":[\"\\\\\",\"!\",\".\",\"'\"]}," ++
            "\"hoverProvider\":true," ++
            "\"definitionProvider\":true," ++
            "\"referencesProvider\":true," ++
            "\"documentSymbolProvider\":true," ++
            "\"signatureHelpProvider\":{\"triggerCharacters\":[\"(\",\",\"]}," ++
            "\"codeActionProvider\":{\"codeActionKinds\":[\"quickfix\"]}" ++
            "},\"serverInfo\":{\"name\":\"tiger-tla\",\"version\":\"" ++ server_version ++ "\"}}";
        try self.push_result(id, body, out_msgs);
    }

    fn push_result(
        self: *Server,
        id: ?std.json.Value,
        result_json: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(result_json.len > 0);
        assert(out_msgs.items.len <= 1024);
        const req_id = id orelse return;
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        try buf.appendSlice(self.gpa, "{\"jsonrpc\":\"2.0\",\"id\":");
        try append_json_id(self.gpa, &buf, req_id);
        try buf.appendSlice(self.gpa, ",\"result\":");
        try buf.appendSlice(self.gpa, result_json);
        try buf.append(self.gpa, '}');
        try out_msgs.append(self.gpa, try buf.toOwnedSlice(self.gpa));
    }

    fn push_error(
        self: *Server,
        id: ?std.json.Value,
        code: i32,
        msg: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(msg.len > 0);
        assert(code < 0);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        try buf.appendSlice(self.gpa, "{\"jsonrpc\":\"2.0\",\"id\":");
        if (id) |rid| {
            try append_json_id(self.gpa, &buf, rid);
        } else {
            try buf.appendSlice(self.gpa, "null");
        }
        try buf.print(self.gpa, ",\"error\":{{\"code\":{d},\"message\":", .{code});
        try lsp_text.append_json_string(self.gpa, &buf, msg);
        try buf.appendSlice(self.gpa, "}}");
        try out_msgs.append(self.gpa, try buf.toOwnedSlice(self.gpa));
    }

    fn on_did_open(self: *Server, params: ?std.json.Value, out_msgs: *std.ArrayList([]u8)) !void {
        assert(out_msgs.items.len <= 1024);
        const td = get_obj_field(params, "textDocument") orelse return;
        const uri = get_str(td, "uri") orelse return;
        const text = get_str(td, "text") orelse return;
        if (uri.len == 0 or text.len > lsp_text.max_doc_bytes) return;
        const lang = get_str(td, "languageId") orelse "";
        const ver = get_int(td, "version") orelse 0;
        const is_cfg = is_cfg_doc(uri, lang);
        assert(uri.len > 0);
        if (self.docs.fetchRemove(uri)) |old| old.value.destroy(self.gpa);
        const doc = try Document.create(self.gpa, uri, text, ver, is_cfg);
        errdefer doc.destroy(self.gpa);
        try self.docs.put(self.gpa, doc.uri, doc);
        try self.reanalyze_and_publish(doc, out_msgs);
    }

    fn on_did_change(self: *Server, params: ?std.json.Value, out_msgs: *std.ArrayList([]u8)) !void {
        assert(out_msgs.items.len <= 1024);
        const td = get_obj_field(params, "textDocument") orelse return;
        const uri = get_str(td, "uri") orelse return;
        const doc = self.docs.get(uri) orelse return;
        assert(doc.uri.len > 0);
        if (get_int(td, "version")) |v| doc.version = v;
        const changes = get_arr_field(params, "contentChanges") orelse return;
        var idx: lsp_text.LineIndex = .{};
        defer idx.deinit(self.gpa);
        try idx.build(self.gpa, doc.text.items);
        for (changes) |ch| {
            if (ch != .object) continue;
            const new_text = get_str(ch, "text") orelse continue;
            const maybe_range = parse_range(ch.object.get("range"));
            lsp_text.apply_change(self.gpa, &doc.text, &idx, maybe_range, new_text) catch return;
        }
        try self.reanalyze_and_publish(doc, out_msgs);
    }

    fn on_did_close(self: *Server, params: ?std.json.Value, out_msgs: *std.ArrayList([]u8)) !void {
        assert(out_msgs.items.len <= 1024);
        const td = get_obj_field(params, "textDocument") orelse return;
        const uri = get_str(td, "uri") orelse return;
        const removed = self.docs.fetchRemove(uri) orelse return;
        const was_cfg = removed.value.is_cfg;
        var clear_buf: std.ArrayList(u8) = .empty;
        errdefer clear_buf.deinit(self.gpa);
        try clear_buf.appendSlice(
            self.gpa,
            "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\"," ++
                "\"params\":{\"uri\":",
        );
        try lsp_text.append_json_string(self.gpa, &clear_buf, uri);
        try clear_buf.appendSlice(self.gpa, ",\"diagnostics\":[]}}");
        try out_msgs.append(self.gpa, try clear_buf.toOwnedSlice(self.gpa));
        const partner = self.find_partner_doc(removed.value.uri, was_cfg);
        removed.value.destroy(self.gpa);
        assert(self.docs.get(uri) == null);
        if (partner) |p| {
            p.analysis.reset_coupling();
            try self.emit_diagnostics_for(p, out_msgs);
        }
    }

    fn on_did_save(self: *Server, params: ?std.json.Value, out_msgs: *std.ArrayList([]u8)) !void {
        assert(out_msgs.items.len <= 1024);
        const td = get_obj_field(params, "textDocument") orelse return;
        const uri = get_str(td, "uri") orelse return;
        const doc = self.docs.get(uri) orelse return;
        assert(doc.uri.len > 0);
        try self.emit_diagnostics_for(doc, out_msgs);
    }

    fn reanalyze_and_publish(
        self: *Server,
        doc: *Document,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(doc.uri.len > 0);
        assert(out_msgs.items.len <= 1024);
        if (doc.is_cfg) {
            try lsp_an.analyze_cfg(doc.text.items, &doc.analysis);
        } else {
            try lsp_an.analyze_tla(doc.text.items, &self.catalog, &doc.analysis);
        }
        if (self.find_partner_doc(doc.uri, doc.is_cfg)) |partner| {
            if (doc.is_cfg) {
                try lsp_an.couple_workspace(&partner.analysis, &doc.analysis, &self.catalog);
            } else {
                try lsp_an.couple_workspace(&doc.analysis, &partner.analysis, &self.catalog);
            }
            try self.emit_diagnostics_for(doc, out_msgs);
            try self.emit_diagnostics_for(partner, out_msgs);
        } else {
            doc.analysis.reset_coupling();
            try self.emit_diagnostics_for(doc, out_msgs);
        }
    }

    fn emit_diagnostics_for(
        self: *Server,
        doc: *const Document,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(doc.uri.len > 0);
        assert(out_msgs.items.len <= 1024);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        try lsp_feat.write_publish_diagnostics(self.gpa, doc.view(), &buf);
        try out_msgs.append(self.gpa, try buf.toOwnedSlice(self.gpa));
    }

    fn find_partner_doc(self: *const Server, uri: []const u8, is_cfg: bool) ?*Document {
        assert(uri.len > 0);
        assert(self.docs.count() <= 100_000);
        const want_cfg = !is_cfg;
        const stem = uri_stem(uri);
        var fallback: ?*Document = null;
        var opposite_count: u32 = 0;
        var it = self.docs.valueIterator();
        while (it.next()) |doc_ptr| {
            const cand = doc_ptr.*;
            if (cand.is_cfg != want_cfg) continue;
            opposite_count += 1;
            fallback = cand;
            if (std.mem.eql(u8, uri_stem(cand.uri), stem)) return cand;
        }
        return if (opposite_count == 1) fallback else null;
    }

    fn partner_view(self: *const Server, doc: *const Document) ?DocView {
        assert(doc.uri.len > 0);
        assert(self.docs.count() <= 100_000);
        const p = self.find_partner_doc(doc.uri, doc.is_cfg) orelse return null;
        return p.view();
    }

    fn on_semantic_tokens(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const doc = self.lookup_doc(params) orelse {
            return self.push_result(id, "{\"data\":[]}", out_msgs);
        };
        assert(doc.uri.len > 0);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try lsp_feat.write_semantic_tokens(
            self.gpa,
            doc.view(),
            self.partner_view(doc),
            &self.catalog,
            &buf,
        );
        try self.push_result(id, buf.items, out_msgs);
    }

    fn on_completion(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const doc = self.lookup_doc(params) orelse {
            return self.push_result(id, "{\"isIncomplete\":false,\"items\":[]}", out_msgs);
        };
        const pos = parse_position(get_obj_field(params, "position")) orelse Position{};
        assert(doc.uri.len > 0);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try lsp_feat.write_completion(
            self.gpa,
            doc.view(),
            self.partner_view(doc),
            pos,
            &self.catalog,
            &buf,
        );
        try self.push_result(id, buf.items, out_msgs);
    }

    fn on_hover(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const doc = self.lookup_doc(params) orelse return self.push_result(id, "null", out_msgs);
        const pos = parse_position(get_obj_field(params, "position")) orelse Position{};
        assert(doc.uri.len > 0);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try lsp_feat.write_hover(
            self.gpa,
            doc.view(),
            self.partner_view(doc),
            pos,
            &self.catalog,
            &buf,
        );
        try self.push_result(id, buf.items, out_msgs);
    }

    fn on_definition(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const doc = self.lookup_doc(params) orelse return self.push_result(id, "null", out_msgs);
        const pos = parse_position(get_obj_field(params, "position")) orelse Position{};
        assert(doc.uri.len > 0);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try lsp_feat.write_definition(self.gpa, doc.view(), self.partner_view(doc), pos, &buf);
        try self.push_result(id, buf.items, out_msgs);
    }

    fn on_references(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const doc = self.lookup_doc(params) orelse return self.push_result(id, "[]", out_msgs);
        const pos = parse_position(get_obj_field(params, "position")) orelse Position{};
        const ctx = get_obj_field(params, "context");
        const inc = get_bool(ctx, "includeDeclaration") orelse true;
        assert(doc.uri.len > 0);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try lsp_feat.write_references(self.gpa, doc.view(), self.partner_view(doc), pos, inc, &buf);
        try self.push_result(id, buf.items, out_msgs);
    }

    fn on_document_symbol(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const doc = self.lookup_doc(params) orelse return self.push_result(id, "[]", out_msgs);
        assert(doc.uri.len > 0);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try lsp_feat.write_document_symbols(self.gpa, doc.view(), &buf);
        try self.push_result(id, buf.items, out_msgs);
    }

    fn on_signature_help(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const doc = self.lookup_doc(params) orelse return self.push_result(id, "null", out_msgs);
        const pos = parse_position(get_obj_field(params, "position")) orelse Position{};
        assert(doc.uri.len > 0);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try lsp_feat.write_signature_help(self.gpa, doc.view(), pos, &self.catalog, &buf);
        try self.push_result(id, buf.items, out_msgs);
    }

    fn on_code_action(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const doc = self.lookup_doc(params) orelse return self.push_result(id, "[]", out_msgs);
        const range = parse_range(get_obj_field(params, "range")) orelse Range{};
        assert(doc.uri.len > 0);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try lsp_feat.write_code_actions(self.gpa, doc.view(), self.partner_view(doc), range, &buf);
        try self.push_result(id, buf.items, out_msgs);
    }

    fn lookup_doc(self: *const Server, params: ?std.json.Value) ?*Document {
        assert(self.docs.count() <= 100_000);
        const td = get_obj_field(params, "textDocument") orelse return null;
        const uri = get_str(td, "uri") orelse return null;
        assert(uri.len <= max_rpc_bytes);
        return self.docs.get(uri);
    }
};

// ---- Native stdio JSON-RPC Content-Length transport (disabled on freestanding/WASM) ----

pub fn run_stdio(gpa: std.mem.Allocator, io: std.Io) !u8 {
    if (comptime builtin.os.tag == .freestanding) {
        return 1;
    }
    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    var stdin_r = std.Io.File.stdin().readerStreaming(io, &rbuf);
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &wbuf);
    assert(rbuf.len == 8192);
    assert(wbuf.len == 8192);
    return run_stream(gpa, &stdin_r.interface, &stdout_w.interface);
}

pub fn run_stream(gpa: std.mem.Allocator, reader: *std.Io.Reader, writer: *std.Io.Writer) !u8 {
    var server = Server.init(gpa);
    defer server.deinit();
    var out_msgs: std.ArrayList([]u8) = .empty;
    defer out_msgs.deinit(gpa);
    assert(!server.exit_requested);
    assert(!server.shutdown_requested);

    while (!server.exit_requested) {
        const payload = read_framed_message(gpa, reader) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        defer gpa.free(payload);
        out_msgs.clearRetainingCapacity();
        try server.handle_json(payload, &out_msgs);
        defer {
            for (out_msgs.items) |m| gpa.free(m);
            out_msgs.clearRetainingCapacity();
        }
        for (out_msgs.items) |msg| {
            try writer.print("Content-Length: {d}\r\n\r\n", .{msg.len});
            try writer.writeAll(msg);
        }
        try writer.flush();
    }
    return if (server.shutdown_requested or !server.exit_requested) 0 else 1;
}

fn read_framed_message(gpa: std.mem.Allocator, reader: *std.Io.Reader) ![]u8 {
    var content_len: ?usize = null;
    var header_line: std.ArrayList(u8) = .empty;
    defer header_line.deinit(gpa);
    var headers_seen: u32 = 0;
    while (headers_seen < 64) : (headers_seen += 1) {
        header_line.clearRetainingCapacity();
        var saw_nl = false;
        while (header_line.items.len < 4096) {
            const b = try reader.takeByte();
            if (b == '\n') {
                saw_nl = true;
                break;
            }
            if (b != '\r') try header_line.append(gpa, b);
        }
        if (!saw_nl) return error.InvalidHeader;
        if (header_line.items.len == 0) break;
        if (std.ascii.startsWithIgnoreCase(header_line.items, "Content-Length:")) {
            const raw = std.mem.trim(u8, header_line.items["Content-Length:".len..], " \t");
            content_len = std.fmt.parseUnsigned(usize, raw, 10) catch return error.InvalidHeader;
        }
    }
    const len = content_len orelse return error.MissingContentLength;
    assert(headers_seen <= 64);
    if (len == 0 or len > max_rpc_bytes) return error.MessageTooLarge;
    const buf = try gpa.alloc(u8, len);
    errdefer gpa.free(buf);
    try reader.readSliceAll(buf);
    assert(buf.len == len);
    return buf;
}

// ---- JSON & URI helpers ----

fn strip_content_length(raw: []const u8) []const u8 {
    assert(raw.len <= max_rpc_bytes);
    const trimmed = std.mem.trimStart(u8, raw, " \t\r\n");
    if (!std.ascii.startsWithIgnoreCase(trimmed, "Content-Length:")) return trimmed;
    const sep = std.mem.indexOf(u8, trimmed, "\r\n\r\n") orelse
        (std.mem.indexOf(u8, trimmed, "\n\n") orelse return trimmed);
    const off: usize = if (trimmed[sep] == '\r') sep + 4 else sep + 2;
    assert(off <= trimmed.len);
    return trimmed[off..];
}

fn is_cfg_doc(uri: []const u8, lang: []const u8) bool {
    assert(uri.len > 0);
    assert(lang.len <= max_rpc_bytes);
    return std.ascii.endsWithIgnoreCase(uri, ".cfg") or
        std.mem.eql(u8, lang, "tlaplus-cfg") or
        std.mem.eql(u8, lang, "tlc-cfg");
}

fn uri_stem(uri: []const u8) []const u8 {
    assert(uri.len > 0);
    assert(uri.len <= max_rpc_bytes);
    if (std.ascii.endsWithIgnoreCase(uri, ".tla")) return uri[0 .. uri.len - 4];
    if (std.ascii.endsWithIgnoreCase(uri, ".cfg")) return uri[0 .. uri.len - 4];
    return uri;
}

fn append_json_id(gpa: std.mem.Allocator, out: *std.ArrayList(u8), id: std.json.Value) !void {
    assert(out.items.len <= max_rpc_bytes);
    switch (id) {
        .integer => |n| try out.print(gpa, "{d}", .{n}),
        .string => |s| try lsp_text.append_json_string(gpa, out, s),
        else => try out.appendSlice(gpa, "null"),
    }
    assert(out.items.len > 0);
}

fn get_obj_field(val: ?std.json.Value, key: []const u8) ?std.json.Value {
    assert(key.len > 0);
    assert(key.len <= 64);
    const v = val orelse return null;
    if (v != .object) return null;
    return v.object.get(key);
}

fn get_str(val: ?std.json.Value, key: []const u8) ?[]const u8 {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_obj_field(val, key) orelse return null;
    return if (f == .string) f.string else null;
}

fn get_int(val: ?std.json.Value, key: []const u8) ?i64 {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_obj_field(val, key) orelse return null;
    return if (f == .integer) f.integer else null;
}

fn get_bool(val: ?std.json.Value, key: []const u8) ?bool {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_obj_field(val, key) orelse return null;
    return if (f == .bool) f.bool else null;
}

fn get_arr_field(val: ?std.json.Value, key: []const u8) ?[]const std.json.Value {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_obj_field(val, key) orelse return null;
    return if (f == .array) f.array.items else null;
}

fn parse_position(val: ?std.json.Value) ?Position {
    assert(@sizeOf(Position) == 8);
    const v = val orelse return null;
    if (v != .object) return null;
    const l = get_int(v, "line") orelse return null;
    const c = get_int(v, "character") orelse return null;
    assert(@sizeOf(Range) == 16);
    return .{
        .line = if (l >= 0) @intCast(@min(l, std.math.maxInt(u32))) else 0,
        .character = if (c >= 0) @intCast(@min(c, std.math.maxInt(u32))) else 0,
    };
}

fn parse_range(val: ?std.json.Value) ?Range {
    assert(@sizeOf(Range) == 16);
    const v = val orelse return null;
    if (v != .object) return null;
    const s = parse_position(v.object.get("start")) orelse return null;
    const e = parse_position(v.object.get("end")) orelse return null;
    assert(@sizeOf(Position) == 8);
    return .{ .start = s, .end = e };
}

// ---- Unit tests: LSP 3.17 conformance + 10,000-frame simulated-typist fuzzer ----

const testing = std.testing;

test "LSP 3.17 full lifecycle, UTF-16 spans, coupled .tla/.cfg diagnostics and quick-fixes" {
    const gpa = testing.allocator;
    var srv = Server.init(gpa);
    defer srv.deinit();

    const init_out = try srv.handle_batch_json(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}",
    );
    defer gpa.free(init_out);
    try testing.expect(std.mem.indexOf(u8, init_out, "\"positionEncoding\":\"utf-16\"") != null);
    try testing.expect(std.mem.indexOf(u8, init_out, "\"semanticTokensProvider\"") != null);

    // Open .tla with Unicode emoji comment, CONSTANT, primed variable, missing UNCHANGED, arity err
    const tla_open =
        "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{" ++
        "\"uri\":\"file:///Demo.tla\",\"languageId\":\"tlaplus\",\"version\":1,\"text\":" ++
        "\"---- MODULE Demo ----\\nEXTENDS Sequences\\nCONSTANT Procs\\n" ++
        "VARIABLES x, y\\n\\\\* 😀 unicode\\nInit == x = 0 /\\\\ y = 0\\n" ++
        "Step(p) == x' = x + 1 /\\\\ Len(x, y) = 2\\nNext == Step(1)\\n====\\n\"}}}";
    const d1 = try srv.handle_batch_json(tla_open);
    defer gpa.free(d1);
    try testing.expect(std.mem.indexOf(u8, d1, "\"missing-unchanged\"") != null);
    try testing.expect(std.mem.indexOf(u8, d1, "\"arity-mismatch\"") != null);

    // Open paired .cfg with undefined ref and unassigned CONSTANT Procs
    const cfg_open =
        "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{" ++
        "\"uri\":\"file:///Demo.cfg\",\"languageId\":\"tlaplus-cfg\",\"version\":1,\"text\":" ++
        "\"INIT Init\\nNEXT Nxt\\n\"}}}";
    const d2 = try srv.handle_batch_json(cfg_open);
    defer gpa.free(d2);
    try testing.expect(std.mem.indexOf(u8, d2, "\"cfg-undefined-ref\"") != null);
    try testing.expect(std.mem.indexOf(u8, d2, "\"unassigned-constant\"") != null);

    // semanticTokens/full includes primed variable (type=2, mod=8)
    const sem = try srv.handle_batch_json(
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"textDocument/semanticTokens/full\"," ++
            "\"params\":{\"textDocument\":{\"uri\":\"file:///Demo.tla\"}}}",
    );
    defer gpa.free(sem);
    try testing.expect(std.mem.indexOf(u8, sem, ",2,8,") != null);

    // hover, definition, references, documentSymbol, completion, signatureHelp, codeAction
    const hov = try srv.handle_batch_json(
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"textDocument/hover\"," ++
            "\"params\":{\"textDocument\":{\"uri\":\"file:///Demo.tla\"}," ++
            "\"position\":{\"line\":6,\"character\":11}}}",
    );
    defer gpa.free(hov);
    try testing.expect(std.mem.indexOf(u8, hov, "Next-state value") != null);

    const def = try srv.handle_batch_json(
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"textDocument/definition\"," ++
            "\"params\":{\"textDocument\":{\"uri\":\"file:///Demo.cfg\"}," ++
            "\"position\":{\"line\":0,\"character\":6}}}",
    );
    defer gpa.free(def);
    try testing.expect(std.mem.indexOf(u8, def, "\"file:///Demo.tla\"") != null);

    const act = try srv.handle_batch_json(
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"textDocument/codeAction\"," ++
            "\"params\":{\"textDocument\":{\"uri\":\"file:///Demo.tla\"}," ++
            "\"range\":{\"start\":{\"line\":6,\"character\":0}," ++
            "\"end\":{\"line\":6,\"character\":6}}}}",
    );
    defer gpa.free(act);
    try testing.expect(std.mem.indexOf(u8, act, "Add UNCHANGED y") != null);

    const sig = try srv.handle_batch_json(
        "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"textDocument/signatureHelp\"," ++
            "\"params\":{\"textDocument\":{\"uri\":\"file:///Demo.tla\"}," ++
            "\"position\":{\"line\":6,\"character\":32}}}",
    );
    defer gpa.free(sig);
    try testing.expect(std.mem.indexOf(u8, sig, "Len(s)") != null);
}

test "10000-frame simulated-typist partial-edit fuzzer: 0 panics, 0 leaks, >=95% recovery" {
    const gpa = testing.allocator;
    const base_tla =
        "---- MODULE FuzzSpec ----\n" ++
        "EXTENDS Naturals, Sequences\n" ++
        "CONSTANT N\n" ++
        "VARIABLES a, b, c\n" ++
        "vars == <<a, b, c>>\n" ++
        "Init == a = 0 /\\ b = 0 /\\ c = <<>>\n" ++
        "S01 == a < N /\\ a' = a + 1 /\\ UNCHANGED <<b, c>>\n" ++
        "S02 == b < N /\\ b' = b + 1 /\\ UNCHANGED <<a, c>>\n" ++
        "S03 == Len(c) < N /\\ c' = Append(c, a) /\\ UNCHANGED <<a, b>>\n" ++
        "S04 == a > 0 /\\ a' = a - 1 /\\ UNCHANGED <<b, c>>\n" ++
        "S05 == b > 0 /\\ b' = b - 1 /\\ UNCHANGED <<a, c>>\n" ++
        "S06 == a = b /\\ a' = 0 /\\ b' = 0 /\\ UNCHANGED c\n" ++
        "S07 == a < b /\\ a' = b /\\ UNCHANGED <<b, c>>\n" ++
        "S08 == b < a /\\ b' = a /\\ UNCHANGED <<a, c>>\n" ++
        "S09 == a + b <= N /\\ a' = a + b /\\ UNCHANGED <<b, c>>\n" ++
        "S10 == a > 1 /\\ a' = a - 1 /\\ b' = b + 1 /\\ UNCHANGED c\n" ++
        "S11 == b > 1 /\\ b' = b - 1 /\\ a' = a + 1 /\\ UNCHANGED c\n" ++
        "S12 == Len(c) > 0 /\\ c' = Tail(c) /\\ UNCHANGED <<a, b>>\n" ++
        "S13 == a = 0 /\\ a' = 1 /\\ UNCHANGED <<b, c>>\n" ++
        "S14 == b = 0 /\\ b' = 1 /\\ UNCHANGED <<a, c>>\n" ++
        "S15 == a = N /\\ a' = 0 /\\ UNCHANGED <<b, c>>\n" ++
        "S16 == b = N /\\ b' = 0 /\\ UNCHANGED <<a, c>>\n" ++
        "S17 == a /= b /\\ a' = b /\\ b' = a /\\ UNCHANGED c\n" ++
        "S18 == Len(c) = 0 /\\ c' = <<a>> /\\ UNCHANGED <<a, b>>\n" ++
        "S19 == Len(c) = 1 /\\ c' = <<b>> /\\ UNCHANGED <<a, b>>\n" ++
        "S20 == a + b = 0 /\\ UNCHANGED vars\n" ++
        "Next == S01 \\/ S02 \\/ S03 \\/ S04 \\/ S05 \\/ S20\n" ++
        "Inv == a <= N /\\ b <= N /\\ Len(c) <= N\n" ++
        "====\n";

    var cat = lsp_cat.ModuleCatalog.init(gpa);
    defer cat.deinit();
    var an = lsp_an.DocAnalysis.init(gpa);
    defer an.deinit();
    var prng = std.Random.DefaultPrng.init(0x5EED_CAFE_1234_5678);
    const rng = prng.random();

    const snippets = [_][]const u8{
        "x",  "'",      " ",          "\\",   "\\in ", "/\\ ", "(",
        ")",  "\"",     "\\* c",      " == ", "a' = ", "Len(",
        "😀",
        "∧",
        "\n", "BadMod", "UNCHANGED ",
    };

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    var total_defs_seen: u64 = 0;
    var recovered_defs_seen: u64 = 0;
    var frames_with_tokens: u64 = 0;

    for (0..10_000) |_| {
        buf.clearRetainingCapacity();
        try buf.appendSlice(gpa, base_tla);
        const body_start: usize = 100;
        const body_end: usize = buf.items.len - 6;
        const pos = body_start + rng.uintLessThan(usize, body_end - body_start);
        const op = rng.uintLessThan(u8, 4);
        if (op == 0) {
            const sn = snippets[rng.uintLessThan(usize, snippets.len)];
            try buf.insertSlice(gpa, pos, sn);
        } else if (op == 1 and pos + 4 < buf.items.len) {
            const del_n = 1 + rng.uintLessThan(usize, 4);
            buf.replaceRangeAssumeCapacity(pos, del_n, "");
        } else if (op == 2) {
            const nl = std.mem.indexOfScalarPos(u8, buf.items, pos, '\n') orelse buf.items.len;
            if (nl > pos) buf.replaceRangeAssumeCapacity(pos, nl - pos, "");
        } else {
            const cut = buf.items.len - 1 - rng.uintLessThan(usize, 24);
            buf.shrinkRetainingCapacity(cut);
        }
        try lsp_an.analyze_tla(buf.items, &cat, &an);
        if (an.tokens.items.len > 1) frames_with_tokens += 1;
        total_defs_seen += an.total_defs;
        recovered_defs_seen += an.parsed_defs;
    }

    try testing.expectEqual(@as(u64, 10_000), frames_with_tokens);
    try testing.expect(total_defs_seen > 0);
    const recovery_pct = (recovered_defs_seen * 100) / total_defs_seen;
    try testing.expect(recovery_pct >= 95);
}

test "lsp adversarial fixes: empty method, oversized header, and quick-fix preservation" {
    const gpa = testing.allocator;
    var srv = Server.init(gpa);
    defer srv.deinit();

    // C3: empty method must return JSON-RPC -32600 error, never abort.
    const empty_res = try srv.handle_batch_json("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"\"}");
    defer gpa.free(empty_res);
    try testing.expect(std.mem.indexOf(u8, empty_res, "-32600") != null);

    // M5: header line >= 4096 bytes without newline must fail with InvalidHeader.
    var long_hdr: [4200]u8 = undefined;
    @memset(&long_hdr, 'A');
    long_hdr[4199] = '\n';
    var fbs = std.Io.Reader.fixed(&long_hdr);
    try testing.expectError(error.InvalidHeader, read_framed_message(gpa, &fbs));

    // H4: arity quick-fix preserves existing arguments; unchanged wraps IF/THEN/ELSE.
    const spec =
        \\---- MODULE QfTest ----
        \\EXTENDS Sequences
        \\VARIABLES x, y
        \\Init == x = <<1>> /\ y = 0
        \\Step ==
        \\  IF Len(x, x) = 1
        \\  THEN x' = <<2>>
        \\  ELSE x' = <<1>>
        \\====
    ;
    const open_msg = try std.fmt.allocPrint(
        gpa,
        "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{{" ++
            "\"textDocument\":{{\"uri\":\"file:///QfTest.tla\",\"languageId\":\"tlaplus\"," ++
            "\"version\":1,\"text\":{f}}}}}}}",
        .{std.json.fmt(spec, .{})},
    );
    defer gpa.free(open_msg);
    const open_out = try srv.handle_batch_json(open_msg);
    defer gpa.free(open_out);

    const ca_req =
        \\{"jsonrpc":"2.0","id":2,"method":"textDocument/codeAction","params":{
        \\"textDocument":{"uri":"file:///QfTest.tla"},
        \\"range":{"start":{"line":4,"character":0},"end":{"line":7,"character":16}},
        \\"context":{"diagnostics":[]}}}
    ;
    const ca_out = try srv.handle_batch_json(ca_req);
    defer gpa.free(ca_out);
    try testing.expect(std.mem.indexOf(u8, ca_out, "Len(x)") != null);
    try testing.expect(std.mem.indexOf(u8, ca_out, ") /\\\\ UNCHANGED y") != null);
}
