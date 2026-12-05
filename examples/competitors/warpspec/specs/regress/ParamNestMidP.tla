---- MODULE ParamNestMidP ----
\* ParamNestInner through a parameterized instance of its own
VARIABLE w
Q(k) == INSTANCE ParamNestInner WITH c <- k
Init == Q(w)!Init
Inc == Q(w)!Inc
====
