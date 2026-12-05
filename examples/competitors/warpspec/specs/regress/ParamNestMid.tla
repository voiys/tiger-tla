---- MODULE ParamNestMid ----
\* ParamNestInner through a named instance of its own
VARIABLE w
I == INSTANCE ParamNestInner WITH c <- w
Init == I!Init
Inc == I!Inc
====
