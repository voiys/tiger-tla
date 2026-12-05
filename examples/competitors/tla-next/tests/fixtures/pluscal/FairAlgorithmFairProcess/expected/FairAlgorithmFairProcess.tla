---- MODULE FairAlgorithmFairProcess ----
EXTENDS Naturals, Sequences, TLC

(*
--fair algorithm FairAlgorithmFairProcess {
  variables n = 0;
  fair+ process (P \in 1..2) { p1: n := n + 1 }
  process (Q = 3) { q1: await n = 2 }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "7c28162a" /\ chksum(tla) = "72cb386e")
VARIABLES pc, n

vars == << pc, n >>

ProcSet == (1..2) \cup {3}

Init == (* Global variables *)
        /\ n = 0
        /\ pc = [self \in ProcSet |-> CASE self \in 1..2 -> "p1"
                                        [] self = 3 -> "q1"]

p1(self) == /\ pc[self] = "p1"
            /\ n' = n + 1
            /\ pc' = [pc EXCEPT ![self] = "Done"]

P(self) == p1(self)

q1 == /\ pc[3] = "q1"
      /\ n = 2
      /\ pc' = [pc EXCEPT ![3] = "Done"]
      /\ n' = n

Q == q1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Q
           \/ (\E self \in 1..2: P(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(Next)
        /\ \A self \in 1..2 : SF_vars(P(self))

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
