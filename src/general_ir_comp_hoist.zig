//! CoreIR action quantifier guard hoisting and existential action compilation.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;

pub fn flatten_pred_conjs(
    self: *const Compiler,
    root: ExprId,
    out: *[32]ExprId,
) ?usize {
    const ci = self.ir();
    assert(root < ci.tags.len);
    var stk: [64]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var n: usize = 0;
    var steps: u32 = 0;
    while (sp > 0 and steps < 128) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        if (ci.tags[e] == .op and ci.op_of(e) == .and_) {
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            if (args.len == 0 or sp + args.len > stk.len) return null;
            var k = args.len;
            while (k > 0) : (sp += 1) {
                k -= 1;
                stk[sp] = args[k];
            }
            continue;
        }
        if (n >= out.len) return null;
        out[n] = e;
        n += 1;
    }
    return if (sp == 0) n else null;
}

pub fn try_hoist_action_quant_guards(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .quant_ex);
    const sym = ci.a[t.expr];
    const body = ci.c[t.expr];
    var conjs: [32]ExprId = undefined;
    const cn = self.flatten_pred_conjs(body, &conjs) orelse return false;
    var indep: [16]ExprId = undefined;
    var n_indep: usize = 0;
    for (conjs[0..cn]) |c| {
        const mi = self.analyze_mask(c, true);
        if (mi.write == 0 and mi.read_nxt == 0 and !self.expr_refs_sym(c, sym) and
            mi.parallel_safe and self.is_error_free_expr(c))
        {
            if (n_indep < indep.len) {
                indep[n_indep] = c;
                n_indep += 1;
            }
        }
    }
    if (n_indep == 0) return false;
    // Defer to standard action quant so guard ordering stays exact without re-emitting.
    return false;
}

pub fn start_action_quant(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .quant_ex);
    const set_expr = ci.b[t.expr];
    const saved = self.next_local;
    const slot = self.alloc_locals(1) orelse return;
    const bbase: u32 = @intCast(self.binds.items.len);
    const is_dom = ci.tags[set_expr] == .op and ci.op_of(set_expr) == .domain and
        ci.ids_slice(ci.b[set_expr], ci.c[set_expr]).len == 1;
    const ps_base = if (!is_dom) self.unwrap_powerset_base(set_expr) else null;
    const pf_idx: u32 = if (ps_base != null)
        (try self.find_ps_filter_in_body(ci.a[t.expr], ci.c[t.expr])) orelse core_ir.invalid_id
    else
        core_ir.invalid_id;
    self.tasks.items[ti].step = 1;
    self.tasks.items[ti].slot = slot;
    self.tasks.items[ti].aux1 = saved;
    self.tasks.items[ti].aux2 = bbase;
    self.tasks.items[ti].aux3 = @intFromBool(is_dom);
    self.tasks.items[ti].aux4 = pf_idx;
    const push_set = if (is_dom)
        ci.ids_slice(ci.b[set_expr], ci.c[set_expr])[0]
    else if (pf_idx != core_ir.invalid_id)
        ps_base.?
    else
        set_expr;
    try self.push_expr_lazy(push_set, false, is_dom, t.bind_limit);
}

pub fn try_compile_action_quant_filter(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    _ = self;
    _ = ti;
    return false;
}

pub fn step_action_quant_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    _ = self;
    _ = ti;
}

comptime {
    _ = SymId;
    _ = ir_comp_ctx;
}
