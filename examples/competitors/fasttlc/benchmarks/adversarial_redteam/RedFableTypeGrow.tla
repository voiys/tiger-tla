---- MODULE RedFableTypeGrow ----
EXTENDS Integers
VARIABLE f
TypeOK == f \in [1..2 -> {"a", "b"}]
Init == f \in [1..2 -> {"a", "b"}]
Flip == \E i \in 1..2 : f' = [f EXCEPT ![i] = IF @ = "a" THEN "b" ELSE "a"]
Grow == f[1] = "b" /\ f[2] = "b" /\ f' = [i \in 1..3 |-> "b"]
Next == Flip \/ Grow
====
