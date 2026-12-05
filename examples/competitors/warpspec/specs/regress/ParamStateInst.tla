---- MODULE ParamStateInst ----
\* P(c, m) == INSTANCE ParamCounter for the counters a and b: ctr <- c reads the parameter, so
\* P(a, 2)!Inc assigns a', P(b, 3)!Keep keeps b and P(a, 2)!Grew tests a'; total <- sum reads
\* no parameter and both instances share it; R(k) reads f[k] as its counter
EXTENDS Naturals
VARIABLES a, b, sum, f
P(c, m) == INSTANCE ParamCounter WITH ctr <- c, total <- sum, Max <- m
R(k) == INSTANCE ParamCounter WITH ctr <- f[k], total <- 0, Max <- 2
Step(x, m) == P(x, m)!Inc

Init == P(a, 2)!Init /\ P(b, 3)!Init /\ f = [k \in 1..2 |-> 0]
Next == \/ Step(a, 2) /\ P(a, 2)!Grew /\ P(b, 3)!Keep /\ UNCHANGED f
        \/ P(b, 3)!Inc /\ UNCHANGED <<a, f>>
        \/ P(a, 2)!Reset /\ UNCHANGED <<b, f>>
        \/ P(b, 3)!Reset /\ P(a, 2)!Keep /\ UNCHANGED f
        \/ sum >= 4 /\ sum' = 0 /\ UNCHANGED <<a, b, f>>
        \/ \E k \in 1..2 : /\ ~R(k)!Full
                           /\ f' = [f EXCEPT ![k] = @ + 1]
                           /\ P(a, 2)!Stay
                           /\ UNCHANGED b

Inv == P(a, 2)!TypeOK /\ P(b, 3)!TypeOK /\ sum <= 5 /\ \A k \in 1..2 : R(k)!TypeOK
NotBothFull == ~(P(a, 2)!Full /\ P(b, 3)!Full)
====
