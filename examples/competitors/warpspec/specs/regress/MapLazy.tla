---------------------------- MODULE MapLazy ----------------------------
\* TLC applies a function [x \in S |-> e] that an operator, a definition or a parameter
\* returns without building it, evaluating e at the key alone, so a key the application
\* never reaches, here one where e divides by zero, raises no error
EXTENDS Naturals
VARIABLES d, v
Init == /\ d \in {{0}, {0, 1}}
        /\ v \in 0..1
Next == UNCHANGED <<d, v>>
F(s) == [i \in s |-> 1 \div (1 - i)]
G(s) == F(s)
Z == [i \in d |-> 1 \div (1 - i)]
C == [i \in {0, 1} |-> 1 \div (1 - i)]
At(f) == f[0]
Holds == /\ F(d)[0] = 1
         /\ G(d)[0] = 1
         /\ Z[0] = 1
         /\ C[0] = 1
         /\ At([i \in d |-> 1 \div (1 - i)]) = 1
         /\ LET H(s) == [i \in s |-> v \div (1 - i)] IN H({0, 1})[0] = v
Bad == [i \in {0, 1} |-> v \div (1 - i)][0] = 0
=============================================================================
