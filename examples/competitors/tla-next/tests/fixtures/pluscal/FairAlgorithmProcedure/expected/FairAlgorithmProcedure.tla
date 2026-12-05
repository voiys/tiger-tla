---- MODULE FairAlgorithmProcedure ----
EXTENDS Naturals, Sequences, TLC

(*
--fair algorithm FairAlgorithmProcedure
variables n = 0;
procedure Up() begin u1:+ n := n + 1; u2:- return; end procedure
begin
  a: call Up();
  b:+ skip;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "7c28162a" /\ chksum(tla) = "cf765854")
VARIABLES pc, n, stack

vars == << pc, n, stack >>

Init == (* Global variables *)
        /\ n = 0
        /\ stack = << >>
        /\ pc = "a"

u1 == /\ pc = "u1"
      /\ n' = n + 1
      /\ pc' = "u2"
      /\ stack' = stack

u2 == /\ pc = "u2"
      /\ pc' = Head(stack).pc
      /\ stack' = Tail(stack)
      /\ n' = n

Up == u1 \/ u2

a == /\ pc = "a"
     /\ stack' = << [ procedure |->  "Up",
                      pc        |->  "b" ] >>
                  \o stack
     /\ pc' = "u1"
     /\ n' = n

b == /\ pc = "b"
     /\ TRUE
     /\ pc' = "Done"
     /\ UNCHANGED << n, stack >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == Up \/ a \/ b
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(Next)

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
