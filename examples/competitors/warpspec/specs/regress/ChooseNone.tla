---------------------------- MODULE ChooseNone ----------------------------
\* A CHOOSE that no element satisfies is TLC's evaluation error wherever it is
\* evaluated, and nowhere else
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x < 2 /\ x' = x + 1

\* at x = 1 no element of {FALSE} is TRUE
InvNone == CHOOSE b \in {x < 1} : b
\* in the initial state, inside the domain of an action's \E
NextNone == \E p \in {CHOOSE b \in {x > 5} : b} : Next
\* at x = 2 no tuple adds up to 2
InvTuple == (CHOOSE <<a, b>> \in {1, 2} \X {x} : a + b = 2) \in {1, 2} \X {0, 1}
\* at x = 1 neither 2 nor 6 is below 2
NextRuntime == x < 2 /\ x' = CHOOSE i \in {x + 1, x + 5} : i < 2

\* never reached: a runtime IF arm, a short-circuited \/ and =>, an \A over an empty set
InvDeadIf == IF x > 5 THEN CHOOSE b \in {x < 1} : b ELSE TRUE
InvShortOr == x < 5 \/ CHOOSE b \in {x < 1} : b
InvImplies == x > 5 => CHOOSE b \in {x < 1} : b
InvEmptyAll == \A i \in {y \in {x} : y > 5} : CHOOSE b \in {x < 1} : b
\* a tuple bound chooses the whole tuple
InvTupleOk == (CHOOSE <<a, b>> \in {1, 2} \X {x} : a + b >= 2) = IF x = 0 THEN <<2, 0>> ELSE <<1, x>>
NextGuarded ==
    /\ x < 2
    /\ (IF x > 5 THEN CHOOSE i \in {} : TRUE ELSE 1) = 1
    /\ x' = IF x > 5 THEN CHOOSE i \in {x} : i > 10 ELSE CHOOSE i \in {x + 1, x + 5} : i < 3
=============================================================================
