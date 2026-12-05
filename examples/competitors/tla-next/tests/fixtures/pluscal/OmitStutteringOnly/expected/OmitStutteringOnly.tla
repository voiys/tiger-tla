---- MODULE OmitStutteringOnly ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm OmitStutteringOnly {
  variables x = 0;
  process (Forever = 0) {
    f: while (TRUE) { x := 1 - x }
  }
  process (Once \in 1..2) {
    o: x := 0
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "1ffbe65c" /\ chksum(tla) = "163a09c0")
VARIABLES pc, x

vars == << pc, x >>

ProcSet == {0} \cup (1..2)

Init == (* Global variables *)
        /\ x = 0
        /\ pc = [self \in ProcSet |-> CASE self = 0 -> "f"
                                        [] self \in 1..2 -> "o"]

f == /\ pc[0] = "f"
     /\ x' = 1 - x
     /\ pc' = [pc EXCEPT ![0] = "f"]

Forever == f

o(self) == /\ pc[self] = "o"
           /\ x' = 0
           /\ pc' = [pc EXCEPT ![self] = "Done"]

Once(self) == o(self)

Next == Forever
           \/ (\E self \in 1..2: Once(self))

Spec == Init /\ [][Next]_vars

\* END TRANSLATION 

====
