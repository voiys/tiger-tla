---- MODULE CfgNames ----
\* A name in a configuration's value is a model value, though the module
\* defines it: TRUE and FALSE are the Booleans.
EXTENDS Naturals
CONSTANT S, B, F(_)
None == CHOOSE n : n \notin Nat
a == 1
ASSUME None \in S
ASSUME S = {None, F(1)} /\ None # F(1)
ASSUME B = TRUE
====
