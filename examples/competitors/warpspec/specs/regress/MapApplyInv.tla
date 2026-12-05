---------------------------- MODULE MapApplyInv ----------------------------
\* an invariant applying a function outside the domain Init picked is TLC's error
\* evaluating that invariant
EXTENDS Integers
VARIABLE f
Init == f \in {[x \in {0, 1} |-> 0], [x \in {0} |-> 0]}
Next == UNCHANGED f
Inv == f[1] = 0
=============================================================================
