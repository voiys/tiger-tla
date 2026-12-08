---- MODULE StepPair ----
EXTENDS Naturals
VARIABLES x, y
Init == x = 0 /\ y = 0
Next == \E d \in 1..2 : x < 6 /\ x' = x + d /\ y' = (y + d) % 3
Spec == Init /\ [][Next]_<<x, y>>
G(v, w) == LET a == v + w  b == a * 2 IN IF a = a THEN b - a ELSE 0
H(v) == LET t == G(v, y) u == G(v, y') IN t + u + G(x', x)
\* true: x' > x on every step
P1 == [][H(x') > H(x)]_<<x, y>>
\* false once y wraps
P2 == [][LET n == y' IN n >= y /\ H(n) >= 0]_<<x, y>>
P3 == [][ENABLED Next => H(x') + H(x) > 0]_<<x, y>>
C1 == LET n == x' + y' IN n < 9 /\ n = x' + y'
====
