---- MODULE Tick ----
\* A counter for an instance with parameters to substitute.
EXTENDS Naturals
CONSTANT Max
VARIABLE c
Init == c = 0
Next == c' = IF c < Max THEN c + 1 ELSE 0
Stay == UNCHANGED c
====
