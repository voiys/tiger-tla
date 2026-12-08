---- MODULE RedFableDivMod ----
EXTENDS Integers
VARIABLES x, q, r, d, z
vars == <<x, q, r, d, z>>
Init == x = -7 /\ q = (-7) \div 3 /\ r = (-7) % 3 /\ d = (-7) - 5 /\ z \in {5}
Next == x' = (IF x = 7 THEN -7 ELSE x + 1) /\ q' = x' \div 3 /\ r' = x' % 3 /\ d' = x' - 5 /\ z' = z
Euclid == x = 3 * q + r /\ r \in 0..2
Spot == ((x = -7) => (q = -3 /\ r = 2)) /\ ((x = -1) => (q = -1 /\ r = 2)) /\ ((x = -3) => (q = -1 /\ r = 0)) /\ ((x = 7) => (q = 2 /\ r = 1))
Under == d = x - 5 /\ d < 3 /\ (0 - d) \div 4 = (5 - x) \div 4 /\ z - 5 = 0
====
