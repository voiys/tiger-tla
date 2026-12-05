---- MODULE SelectorsViolated ----
\* An invariant reached only through selectors: Q!(3), the body of Q's quantifier at 3, is
\* false once x is 4, and M!Bound!lab(1), a label through an INSTANCE, holds throughout.
\* TLC stops at the third state, x = 4 after x = 2, with 5 distinct states and 7 generated
EXTENDS SelectorsBase
M == INSTANCE SelectorsM WITH K <- 0, y <- x
Init == x = 0
Next == \E d \in {1, 2} : x' = (x + d) % 5
Q == \A k \in 0..4 : k + x < 7
Inv == M!P(1)!lab /\ Q!(3)
====
