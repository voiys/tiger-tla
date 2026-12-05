---- MODULE VersionOmitPc ----
EXTENDS Naturals

(* --algorithm VersionOmitPc
variables x = 0;
begin
  loop: while TRUE do
          x := (x + 1) % 4;
        end while;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "e4fd4a07" /\ chksum(tla) = "4c536d50")
VARIABLES pc, x

vars == << pc, x >>

Init == (* Global variables *)
        /\ x = 0
        /\ pc = "loop"

loop == /\ pc = "loop"
        /\ x' = (x + 1) % 4
        /\ pc' = "loop"

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == loop
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 
====
