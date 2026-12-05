------------------------------- MODULE Counter -------------------------------
(* A counter that counts up to N and wraps to 0. *)
EXTENDS Naturals

CONSTANT N

VARIABLE x

TypeOK == x \in 0..N

Init == x = 0

Next == x' = IF x < N THEN x + 1 ELSE 0

Spec == Init /\ [][Next]_x /\ WF_x(Next)

\* Violated once x reaches N (CounterSmall.cfg): a trace of N + 1 states.
Small == x < N

=============================================================================
