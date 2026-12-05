---- MODULE AutoLabelMultiprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm AutoLabelMultiprocess {
  variables x = 0;
  process (P \in 1..2) {
    while (x < 2) { x := x + 1 };
    x := 5;
    either { x := 6 } or { x := 7; x := 8 }
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "c7dde1c3" /\ chksum(tla) = "24e07018")
VARIABLES pc, x

vars == << pc, x >>

ProcSet == (1..2)

Init == (* Global variables *)
        /\ x = 0
        /\ pc = [self \in ProcSet |-> "Lbl_1"]

Lbl_1(self) == /\ pc[self] = "Lbl_1"
               /\ IF x < 2
                     THEN /\ x' = x + 1
                          /\ pc' = [pc EXCEPT ![self] = "Lbl_1"]
                     ELSE /\ x' = 5
                          /\ \/ /\ pc' = [pc EXCEPT ![self] = "Lbl_2"]
                             \/ /\ pc' = [pc EXCEPT ![self] = "Lbl_3"]

Lbl_2(self) == /\ pc[self] = "Lbl_2"
               /\ x' = 6
               /\ pc' = [pc EXCEPT ![self] = "Done"]

Lbl_3(self) == /\ pc[self] = "Lbl_3"
               /\ x' = 7
               /\ pc' = [pc EXCEPT ![self] = "Lbl_4"]

Lbl_4(self) == /\ pc[self] = "Lbl_4"
               /\ x' = 8
               /\ pc' = [pc EXCEPT ![self] = "Done"]

P(self) == Lbl_1(self) \/ Lbl_2(self) \/ Lbl_3(self) \/ Lbl_4(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in 1..2: P(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
