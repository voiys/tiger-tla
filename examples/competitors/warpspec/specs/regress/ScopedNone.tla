---- MODULE ScopedNone ----
\* None has no value TLC can compute; the cfg gives it one with None = [ScopedNone]none
CONSTANT Vals
None == CHOOSE v : v \notin Vals
Pick(S) == IF S = {} THEN None ELSE CHOOSE v \in S : TRUE
====
