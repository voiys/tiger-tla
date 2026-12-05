---------------------------- MODULE MapExceptErr ----------------------------
\* TLC evaluates an EXCEPT path's indexes before it looks a key up, so an error in a
\* later index stops the run even where the first key is outside the domain
EXTENDS Integers
VARIABLES f, k
Init == /\ f \in {[i \in {0} |-> <<1>>], [i \in {0, 1} |-> <<1>>]}
        /\ k = 0
Next == /\ f' = [f EXCEPT ![99][1 \div k] = 0]
        /\ k' = k
=============================================================================
