----------------------------- MODULE NegLiteral -----------------------------
\* b is FALSE, so (-1) + (IF b THEN x ELSE -2) is -3 in every state: Inv fails
\* in the initial state and Exact holds. A negative constant must not take the
\* sum into its negation's scope, -(1 + (IF b THEN x ELSE -2))
EXTENDS Integers
VARIABLES x, b
Init == x \in 0..2 /\ b = FALSE
Next == UNCHANGED <<x, b>>
Inv == 0 < (-1) + (IF b THEN x ELSE -2)
Exact == /\ (-1) + (IF b THEN x ELSE -2) = -3
         /\ (-5) + (IF b THEN x ELSE x + 2) = x - 3
         /\ (-3) * (IF b THEN 0 ELSE x) = 0 - 3 * x
=============================================================================
