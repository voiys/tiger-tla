---- MODULE CliUnixEOL ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm GotoDone
variables x = 0;
begin
  loop: while TRUE do
          x := x + 1;
          if x > 2 then goto Done; end if;
        end while;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "40db76d9" /\ chksum(tla) = "f8bbb0a7")
VARIABLES pc, x

vars == << pc, x >>

Init == (* Global variables *)
        /\ x = 0
        /\ pc = "loop"

loop == /\ pc = "loop"
        /\ x' = x + 1
        /\ IF x' > 2
              THEN /\ pc' = "Done"
              ELSE /\ pc' = "loop"

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == loop
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
