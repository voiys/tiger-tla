---- MODULE ErrorMacroArity ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ErrorMacroArity
variables x = 0;
macro Set(v, w) begin v := w; end macro
begin
  a: Set(x);
end algorithm
*)

====
