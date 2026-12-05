-------------------------- MODULE MapExceptAbsent ---------------------------
\* TLC evaluates an EXCEPT's replacement only where its key is in the domain, so one that
\* fails leaves a function without that key unchanged
EXTENDS Integers
VARIABLE f
Init == f \in {[i \in {1} |-> 4], [i \in {0, 1} |-> 4]}
Next == UNCHANGED f
Absent == 0 \notin DOMAIN f => [f EXCEPT ![0] = [i \in {1} |-> 1][2]] = f
Present == 0 \in DOMAIN f => [f EXCEPT ![0] = [i \in {1} |-> 1][2]] = f
=============================================================================
