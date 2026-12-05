---- MODULE WithC ----
EXTENDS Naturals, Sequences, TLC
CONSTANT Accts

(*
--algorithm WithC {
  variables bal = [a \in Accts |-> 5];
  process (Xfer \in 1..2)
    variable moved = 0;
  {
    x: with (from \in Accts, to \in Accts \ {from}, amt \in 1..bal[from]) {
         bal[from] := bal[from] - amt || bal[to] := bal[to] + amt;
         moved := amt
       }
  }
}
*)

====
