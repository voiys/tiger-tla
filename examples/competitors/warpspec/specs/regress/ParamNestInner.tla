---- MODULE ParamNestInner ----
\* A counter whose LOCAL operator binds k, the name the instances below give their parameter
EXTENDS Naturals
VARIABLE c
LOCAL Hidden(k) == k
Init == c = 0
Inc == c < 2 /\ c' = Hidden(c) + 1
====
