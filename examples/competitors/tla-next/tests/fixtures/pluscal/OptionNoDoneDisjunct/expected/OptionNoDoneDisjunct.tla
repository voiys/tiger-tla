---- MODULE OptionNoDoneDisjunct ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm OptionNoDoneDisjunct {
  variables x = 0;
  process (P \in 1..2) { p1: x := x + 1 }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "14809e75" /\ chksum(tla) = "82f1b19e")
VARIABLES pc, x

vars == << pc, x >>

ProcSet == (1..2)

Init == (* Global variables *)
        /\ x = 0
        /\ pc = [self \in ProcSet |-> "p1"]

p1(self) == /\ pc[self] = "p1"
            /\ x' = x + 1
            /\ pc' = [pc EXCEPT ![self] = "Done"]

P(self) == p1(self)

Next == (\E self \in 1..2: P(self))

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
