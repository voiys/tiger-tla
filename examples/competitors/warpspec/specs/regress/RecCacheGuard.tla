---- MODULE RecCacheGuard ----
\* A recursion loop staged where one guard holds is not reused where it may not: the
\* second Spin(x) runs at x = 1, where the first, under x = 0, did not, and overflows
\* TLC's stack there
EXTENDS Naturals
RECURSIVE Spin(_)
Spin(n) == IF n = 0 THEN 0 ELSE Spin(n)
VARIABLE x
Init == x = 0
Next == x' = 1 - x
Inv == /\ (x = 0 /\ Spin(x) = 0) = (Spin(x) = 0)
       /\ (IF x = 0 THEN Spin(x) ELSE 0) = Spin(x)
====
