---------------- MODULE LargeLive ----------------
EXTENDS Naturals
CONSTANT N
VARIABLE v
Init == v = 0
Next == v' = IF v < N - 1 THEN v + 1 ELSE 0
Spec == Init /\ [][Next]_v
Progress == []<>(v = 0)
==================================================
