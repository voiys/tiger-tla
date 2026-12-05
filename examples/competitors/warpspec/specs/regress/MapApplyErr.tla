---------------------------- MODULE MapApplyErr ----------------------------
\* applying a function whose domain Init picks outside that domain is TLC's error, reached
\* first where the domain is {0}; EXCEPT outside the domain leaves the function as it is
EXTENDS Integers
VARIABLES f, k
Init == /\ f \in {[x \in {0} |-> 0], [x \in {0, 1} |-> 0]}
        /\ k = 0
Next == /\ k < 3
        /\ f' = [f EXCEPT ![k + 1] = @ + 1]
        /\ f[k] < 5
        /\ k' = k + 1
=============================================================================
