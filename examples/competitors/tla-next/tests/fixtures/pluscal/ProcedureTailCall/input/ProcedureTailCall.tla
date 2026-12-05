---- MODULE ProcedureTailCall ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcedureTailCall
variable result = 0;
procedure Finish(b = 0)
variable temp = b;
begin
  finish: result := temp;
          return;
end procedure
procedure Start(a = 0)
variable saved = a + 1;
begin
  start: call Finish(saved);
         return;
end procedure
process Worker \in {1, 2}
begin
  work: call Start(self);
end process
end algorithm
*)

====
