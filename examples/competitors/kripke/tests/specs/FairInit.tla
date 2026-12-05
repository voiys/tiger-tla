------------------------------- MODULE FairInit -------------------------------
\* An action that fails to evaluate, under weak fairness, and an invariant
\* the initial state violates: TLC evaluates a state's fairness (ENABLED
\* Bad) once its successors are found, after its invariants, so the
\* violation is reported and not Bad's error.
EXTENDS Integers
VARIABLE x
Init == x = 0
Bad == x' = <<5>>[x + 2]
Spec == Init /\ [][Bad]_x /\ WF_x(Bad)
Inv == x > 0
Live == <>(x = 1)
=============================================================================
