---- MODULE RedAstraSignedCycle ----
EXTENDS Integers
VARIABLES x, q, r
Init == /\ x = -5
        /\ q = -2
        /\ r = 1
Next == /\ x' = (IF x = 5 THEN -5 ELSE x + 1)
        /\ q' = x' \div 3
        /\ r' = x' % 3
Arithmetic == /\ x \in -5..5
              /\ q \in -2..1
              /\ r \in 0..2
              /\ x = 3 * q + r
====
