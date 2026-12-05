---- MODULE ParamNest ----
\* Stateful instances nested in instances, a parameter named as a name the instantiated
\* module binds, and a variable substituted by an ENABLED state predicate
EXTENDS Naturals
VARIABLES x, y, z
P(k) == INSTANCE ParamNestMid WITH w <- k
J == INSTANCE ParamNestMidP WITH w <- y
R(k) == INSTANCE ParamNestLevel WITH s <- (ENABLED (k' = 0 /\ k < 2))
Init == P(x)!Init /\ J!Init /\ z = 0
Next == \/ P(x)!Inc /\ UNCHANGED <<y, z>>
        \/ J!Inc /\ UNCHANGED <<x, z>>
        \/ z' = 1 - z /\ UNCHANGED <<x, y>>
Inv == /\ R(x)!State = (x < 2)
       /\ R(y)!State = (y < 2)
       /\ x <= 2 /\ y <= 2
====
