---- MODULE SetElemKindError ----
\* a set of integers compared with a set of strings: TLC stops comparing their elements
EXTENDS Naturals
VARIABLE s
Init == s = {0}
Next == UNCHANGED s
Inv == s # {"s"}
====
