---- MODULE FairProcess ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm FairProcess
variables tok = 0;
fair process Weak \in 1..2
begin
  wk1: await tok = 0;
       tok := self;
  wk2: tok := 0;
end process
fair+ process Strong \in 3..4
begin
  st1: await tok = 0;
       tok := self;
  st2: tok := 0;
end process
process Unfair = 5
begin
  un1: tok := 0;
end process
fair process One = 6
begin
  on1: skip;
end process
end algorithm
*)

====
