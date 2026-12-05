---- MODULE FairAlgorithmProcedure ----
EXTENDS Naturals, Sequences, TLC

(*
--fair algorithm FairAlgorithmProcedure
variables n = 0;
procedure Up() begin u1:+ n := n + 1; u2:- return; end procedure
begin
  a: call Up();
  b:+ skip;
end algorithm
*)

====
