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
\* BEGIN TRANSLATION (chksum(pcal) = "376dc15c" /\ chksum(tla) = "8969bce2")
VARIABLES pc, bal, moved

vars == << pc, bal, moved >>

ProcSet == (1..2)

Init == (* Global variables *)
        /\ bal = [a \in Accts |-> 5]
        (* Process Xfer *)
        /\ moved = [self \in 1..2 |-> 0]
        /\ pc = [self \in ProcSet |-> "x"]

x(self) == /\ pc[self] = "x"
           /\ \E from \in Accts:
                \E to \in Accts \ {from}:
                  \E amt \in 1..bal[from]:
                    /\ bal' = [bal EXCEPT ![from] = bal[from] - amt,
                                          ![to] = bal[to] + amt]
                    /\ moved' = [moved EXCEPT ![self] = amt]
           /\ pc' = [pc EXCEPT ![self] = "Done"]

Xfer(self) == x(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in 1..2: Xfer(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
