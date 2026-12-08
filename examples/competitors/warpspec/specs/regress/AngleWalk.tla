---- MODULE AngleWalk ----
\* <<A>>_x walks A's successors, which assign x', before it tests that x changed
VARIABLE x
Init == x = FALSE
A == x' = ~x
Next == <<A>>_x
====
