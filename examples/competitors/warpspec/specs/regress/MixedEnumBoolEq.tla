---- MODULE MixedEnumBoolEq ----
\* x holds an integer or a Boolean, so x # b compares two Booleans once both are TRUE
VARIABLES b, x
Init == b = FALSE /\ x = 0
Next == b' = TRUE /\ x' = TRUE
Inv == b => x # b
====
