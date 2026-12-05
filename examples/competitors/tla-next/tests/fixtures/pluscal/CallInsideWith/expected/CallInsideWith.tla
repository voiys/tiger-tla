---- MODULE CallInsideWith ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm CallInsideWith
variables x = 0;
procedure R() begin r: return; end procedure
begin
  a: with i \in 1..2 do
       call R();
     end with;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "bbec51f9" /\ chksum(tla) = "7b47515d")
VARIABLES pc, x, stack

vars == << pc, x, stack >>

Init == (* Global variables *)
        /\ x = 0
        /\ stack = << >>
        /\ pc = "a"

r == /\ pc = "r"
     /\ pc' = Head(stack).pc
     /\ stack' = Tail(stack)
     /\ x' = x

R == r

a == /\ pc = "a"
     /\ \E i \in 1..2:
          /\ stack' = << [ procedure |->  "R",
                           pc        |->  "Done" ] >>
                       \o stack
          /\ pc' = "r"
     /\ x' = x

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == R \/ a
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
