---- MODULE CliNoDoneDisjunct ----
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
\* BEGIN TRANSLATION (chksum(pcal) = "40db76d9" /\ chksum(tla) = "cc5225cd")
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

Next == loop

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
