---- MODULE ConcreteCounter ----
EXTENDS Naturals
VARIABLES x, step
Init == x = 0 /\ step = 0
Next ==
  /\ x' = IF x < 2 THEN x + 1 ELSE 0
  /\ step' = IF step < 5 THEN step + 1 ELSE 0
Spec == Init /\ [][Next]_<<x, step>>
M == INSTANCE AbstractCounter WITH c <- x
Refines == M!Spec
====
