---- MODULE TlapsSkip ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = IF x < 2 THEN x + 1 ELSE 0
Spec == Init /\ [][Next]_x
Inv == x \in 0..2
THEOREM Safety == Spec => []Inv
PROOF OBVIOUS
COROLLARY C1 == Init => Inv
BY DEF Init, Inv
====
