---- MODULE RuntimeRegisterIf ----
\* An IF on a register that its THEN arm writes: TLC evaluates one arm, so the write does not
\* turn the test to the ELSE arm, and an action whose guard fails writes nothing
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0 /\ TLCSet(1, 0)
Flip == x < 4 /\ IF TLCGet(1) = 0 THEN TLCSet(1, 1) /\ x' = x + 1 ELSE TLCSet(1, 0) /\ x' = x + 2
Never == x > 9 /\ TLCSet(1, 7) /\ x' = x
Next == Flip \/ Never
Inv == PrintT(<<x, TLCGet(1)>>)
====
