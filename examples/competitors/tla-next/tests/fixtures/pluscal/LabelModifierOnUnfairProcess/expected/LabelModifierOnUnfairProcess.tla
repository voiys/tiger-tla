---- MODULE LabelModifierOnUnfairProcess ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm LabelModifierOnUnfairProcess {
  variables x = 0;
  process (P = 1) {
    a:+ x := 1
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "aaff6ea2" /\ chksum(tla) = "b95a4b56")
VARIABLES pc, x

vars == << pc, x >>

ProcSet == {1}

Init == (* Global variables *)
        /\ x = 0
        /\ pc = [self \in ProcSet |-> "a"]

a == /\ pc[1] = "a"
     /\ x' = 1
     /\ pc' = [pc EXCEPT ![1] = "Done"]

P == a

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == P
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
