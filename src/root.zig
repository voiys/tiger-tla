pub const intern = @import("intern.zig");
pub const types = @import("types.zig");
pub const ast = @import("ast.zig");
pub const lexer = @import("lexer.zig");
pub const parser = @import("parser.zig");
pub const cfg_parser = @import("cfg_parser.zig");
pub const module_loader = @import("module_loader.zig");
pub const value = @import("value.zig");
pub const stdlib = @import("stdlib.zig");
pub const eval = @import("eval.zig");
pub const general_bfs = @import("general_bfs.zig");
pub const bitpack_ir = @import("bitpack_ir.zig");
pub const bitpack_bfs = @import("bitpack_bfs.zig");
pub const bitpack_infer = @import("bitpack_infer.zig");
pub const liveness = @import("liveness.zig");
pub const pipeline = @import("pipeline.zig");

test {
    _ = intern;
    _ = types;
    _ = ast;
    _ = lexer;
    _ = parser;
    _ = cfg_parser;
    _ = module_loader;
    _ = value;
    _ = stdlib;
    _ = eval;
    _ = general_bfs;
    _ = bitpack_ir;
    _ = bitpack_bfs;
    _ = bitpack_infer;
    _ = liveness;
    _ = pipeline;
}
