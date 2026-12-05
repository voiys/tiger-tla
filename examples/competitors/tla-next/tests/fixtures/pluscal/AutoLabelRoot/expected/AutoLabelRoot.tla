---- MODULE AutoLabelRoot ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm AutoLabelRoot {
  variables x = 0;
  {
    x := 1;
    while (x < 3) { x := x + 1 };
    x := 0
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "d46785ec" /\ chksum(tla) = "ae939225")
VARIABLES pc, x

vars == << pc, x >>

Init == (* Global variables *)
        /\ x = 0
        /\ pc = "step1"

step1 == /\ pc = "step1"
         /\ x' = 1
         /\ pc' = "step2"

step2 == /\ pc = "step2"
         /\ IF x < 3
               THEN /\ x' = x + 1
                    /\ pc' = "step2"
               ELSE /\ x' = 0
                    /\ pc' = "Done"

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == step1 \/ step2
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
