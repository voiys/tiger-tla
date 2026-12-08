---- MODULE ViewStringOrder ----
\* TLC orders strings by when it interned each, not by their text: "zq" before "qz". Under
\* VIEW V the two successors share a view, so TLC keeps x = "zq" and P fails; without the
\* VIEW, Inv first fails on x = "zq"
VARIABLES x, phase
Init == x = "init" /\ phase = FALSE
Step == /\ ~phase
        /\ phase' = TRUE
        /\ x' \in {"zq", "qz"}
Hold == phase /\ UNCHANGED <<x, phase>>
Next == Step \/ Hold
V == phase
P == []<>(x # "zq")
Inv == x = "init"
====
