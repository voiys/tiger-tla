---- MODULE FairAlgorithmUniprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--fair algorithm FairAlgorithmUniprocess
variables n = 0;
begin
  inc: while n < 3 do
         n := n + 1;
       end while;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "7c28162a" /\ chksum(tla) = "d2073641")
VARIABLES pc, n

vars == << pc, n >>

Init == (* Global variables *)
        /\ n = 0
        /\ pc = "inc"

inc == /\ pc = "inc"
       /\ IF n < 3
             THEN /\ n' = n + 1
                  /\ pc' = "inc"
             ELSE /\ pc' = "Done"
                  /\ n' = n

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == inc
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(Next)

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
