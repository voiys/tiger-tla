---------------------------- MODULE MapQuant ----------------------------
\* \E and \A over functions whose domain varies, whose order TLC visits them in is not
\* known at generation: without an error any order gives TLC's result, an error no member
\* pre-empts is TLC's, and one a deciding member may pre-empt stops the run
EXTENDS Integers
VARIABLE d
Init == d \in {{1, 2}, {1}}
Next == UNCHANGED d
S == {[i \in d |-> 3 - k] : k \in d}
Some == \E g \in S : g[1] = 2
All == \A g \in S : g[1] \in {1, 2} /\ (2 \in DOMAIN g => g[2] = g[1])
Err == \E g \in S : g[99] = 0
Order == \E g \in S : IF g[1] = 2 THEN TRUE ELSE g[99] = 0
=============================================================================
