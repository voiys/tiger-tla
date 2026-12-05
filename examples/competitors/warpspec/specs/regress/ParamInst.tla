---- MODULE ParamInst ----
\* Ops(k) == INSTANCE ParamOps, used with a bound k, a state expression and a nested
\* argument; ParamOps's Cap reads this module's Cap
EXTENDS Naturals
VARIABLES x, n

Cap == 6

Ops(k) == INSTANCE ParamOps

Init == x = 0 /\ n = 0

Next == \/ \E k \in 1..3 : /\ Ops(k)!Positive
                           /\ x < Cap
                           /\ x' = Ops(k)!Add(x)
                           /\ n' = Ops(k)!Steps((x))
        \/ x = Cap /\ UNCHANGED <<x, n>>

TypeOK == x \in 0..Cap /\ n \in 0..Cap

Inv == Ops(x + 1)!Within(x) /\ (x = Cap => Ops(1)!Steps(x) = 0)
====
