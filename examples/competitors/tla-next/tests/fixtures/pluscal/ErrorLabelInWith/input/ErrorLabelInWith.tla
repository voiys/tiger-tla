---- MODULE ErrorLabelInWith ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ErrorLabelInWith
variables x = 0;
begin
  a: with i \in 1..2 do
       x := i;
  b:   x := x + 1;
     end with;
end algorithm
*)

====
