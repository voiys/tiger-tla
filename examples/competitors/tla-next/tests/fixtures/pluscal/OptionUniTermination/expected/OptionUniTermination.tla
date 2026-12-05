---- MODULE OptionUniTermination ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm OptionUniTermination
variables n = 0;
begin
  u1: n := n + 1;
  u2: n := n + 1;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "796ed62" /\ chksum(tla) = "abeb50e")
VARIABLES pc, n

vars == << pc, n >>

Init == (* Global variables *)
        /\ n = 0
        /\ pc = "u1"

u1 == /\ pc = "u1"
      /\ n' = n + 1
      /\ pc' = "u2"

u2 == /\ pc = "u2"
      /\ n' = n + 1
      /\ pc' = "Done"

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == u1 \/ u2
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(Next)

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
