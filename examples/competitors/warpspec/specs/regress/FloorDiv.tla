------------------------------ MODULE FloorDiv ------------------------------
\* TLC's \div floors the quotient for either sign of the divisor, so the
\* remainder a - b * (a \div b) takes the divisor's sign; a Euclidean quotient
\* leaves a remainder of 1 for 1 \div (-2). TLC's % needs a positive divisor
EXTENDS Integers
VARIABLES x, d
Init == x \in -7..7 /\ d \in {-3, -2, -1, 1, 2, 3}
Next == UNCHANGED <<x, d>>
Rem(a, b) == a - b * (a \div b)
Floors(a, b) == IF b > 0 THEN 0 <= Rem(a, b) /\ Rem(a, b) < b
                         ELSE b < Rem(a, b) /\ Rem(a, b) <= 0
Inv == /\ Floors(x, d)
       /\ Floors(x, -2)
       /\ Floors(-7, d)
       /\ x \div (-2) \in -4..3
       /\ (x \div (-2) = 3) = (x \in {-7, -6})
       /\ <<1 \div (-2), (-1) \div (-2), 7 \div (-2), (-7) \div (-2), (-7) \div 2>>
            = <<-1, 0, -4, 3, -4>>
       /\ x % 3 \in 0..2
       /\ (-1) + (IF d > 0 THEN x ELSE -2) = IF d > 0 THEN x - 1 ELSE -3
\* stops on the first state with d < 0
ModErr == x % d \in Int
=============================================================================
