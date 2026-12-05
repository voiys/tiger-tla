---- MODULE ScopedValue ----
\* `None = [ScopedNone]none` gives ScopedNone's None the model value none in the named
\* instance S and in the parameterized instance Q(k) alike; the root's own None is untouched
EXTENDS Naturals
VARIABLES x, y
None == 7
S == INSTANCE ScopedNone WITH Vals <- {1, 2}
Q(k) == INSTANCE ScopedNone WITH Vals <- {k}
Init == x = S!None /\ y = None
Next == \/ x = S!None /\ x' = 1 /\ UNCHANGED y
        \/ x \in 1..2 /\ y > 4 /\ x' = Q(x)!None /\ y' = y - 1
        \/ x = Q(3)!Pick({}) /\ y > 4 /\ x' = S!Pick({2}) /\ UNCHANGED y
Inv == x \in {1, 2, S!None} /\ y \in 4..7 /\ S!None = Q(1)!None
====
