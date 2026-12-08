---- MODULE FunDef ----
\* A function definition whose body does not apply it is [u \in S |-> e],
\* evaluated as a whole where the next state is not complete yet.
EXTENDS Naturals
VARIABLE x, y
f[u \in {1, 2}, v \in {3}] == u + v
Init == x = 0 /\ y = TRUE
Next == x' = 1 - x /\ y' = (f = [p \in {1, 2} \X {3} |-> p[1] + p[2]])
Inv == y
====
