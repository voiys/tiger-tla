---- MODULE VersionFairUniprocess ----
EXTENDS Naturals

(* --algorithm VersionFairUniprocess
variables x = 0;
fair begin
  a: while x < 3 do
       x := x + 1;
     end while;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "a7a735a8" /\ chksum(tla) = "9f41b206")
VARIABLES pc, x

vars == << pc, x >>

Init == (* Global variables *)
        /\ x = 0
        /\ pc = "a"

a == /\ pc = "a"
     /\ IF x < 3
           THEN /\ x' = x + 1
                /\ pc' = "a"
           ELSE /\ pc' = "Done"
                /\ x' = x

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == a
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(Next)

Termination == <>(pc = "Done")

\* END TRANSLATION 
====
