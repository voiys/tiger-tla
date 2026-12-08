---- MODULE Gen ----
\* Each form TLC enumerates a next state from: \E, CASE, IF, LET, an
\* operator's parameter standing for a variable, UNCHANGED of a tuple,
\* \in, \/, and a condition on a variable already given a value.
EXTENDS Naturals
VARIABLES x, y, z
vars == <<x, y, z>>
Set(v, e) == v' = e
Init == x \in 0..1 /\ y = 0 /\ z \in {"a", "b"}
Next ==
    \/ \E d \in 1..2 : x' = (x + d) % 4 /\ x' # 3 /\ UNCHANGED <<y, z>>
    \/ CASE y = 0 -> Set(y, 1) /\ UNCHANGED <<x, z>>
         [] y = 1 -> Set(y, 2) /\ UNCHANGED <<x, z>>
         [] OTHER -> y' = 0 /\ UNCHANGED <<x, z>>
    \/ LET w == IF z = "a" THEN "b" ELSE "a" IN z' = w /\ UNCHANGED x /\ y' \in {y}
====
