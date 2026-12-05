---- MODULE TracePruned ----
\* The counterexample ends in a state CONSTRAINT prunes, which TLC checks the invariant on
\* though it never keeps it: the trace prints it from the slot's own values, a set literal
\* with runtime elements and a record among them
EXTENDS Naturals
VARIABLES x, pair, r

Init == x = 0 /\ pair = {0} /\ r = [a |-> 0, b |-> "lo"]
Up(d) == /\ x' = x + d
         /\ pair' = {x + d, x}
         /\ r' = [a |-> x + d, b |-> IF x + d > 3 THEN "hi" ELSE "lo"]
Next == \E d \in {1, 2} : Up(d)

Small == x <= 3
Inv == r.b = "lo"
====
