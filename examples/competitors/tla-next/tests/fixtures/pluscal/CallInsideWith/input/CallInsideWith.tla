---- MODULE CallInsideWith ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm CallInsideWith
variables x = 0;
procedure R() begin r: return; end procedure
begin
  a: with i \in 1..2 do
       call R();
     end with;
end algorithm
*)

====
