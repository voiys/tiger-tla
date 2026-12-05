---- MODULE InvRuntimeNotBoolean ----
EXTENDS Naturals
VARIABLE x
Init == x \in 1..2
Next == UNCHANGED x
Inv == x
Prop == x
====
