---- MODULE RuntimeConstraintRead ----
\* The CONSTRAINT reads an unset register only where an earlier conjunct holds, so the state
\* it prunes first raises no error
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x < 1 /\ x' = x + 1
Con == x % 2 = 0 /\ (IF x = 0 THEN TRUE ELSE TLCGet(0) = 0)
====
