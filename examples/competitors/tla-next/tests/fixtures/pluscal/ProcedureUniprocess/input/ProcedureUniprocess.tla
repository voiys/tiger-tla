---- MODULE ProcedureUniprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcedureUniprocess
variables result = 0;
procedure Add(a, b = 1)
variables tmp = 0;
begin
  add1: tmp := a + b;
  add2: result := tmp;
        return;
end procedure
begin
  m1: call Add(1, 2);
  m2: call Add(result, result);
  m3: assert result = 6;
end algorithm
*)

====
