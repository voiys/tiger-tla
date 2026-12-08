---- MODULE Theorems ----
\* THEOREM T == e defines T, as ASSUME A == e does; proofs are skipped, and
\* a theorem ASSUME ... PROVE ... defines nothing.
EXTENDS Naturals
THEOREM Two == 1 + 1 = 2
THEOREM Sum == \A n \in 0..3 : n + n = 2 * n
  PROOF
  <1>1. TRUE
    OBVIOUS
  <1>2. QED
    BY <1>1
LEMMA Seq == ASSUME NEW k \in Nat PROVE k + 0 = k
  OBVIOUS
COROLLARY Big == 2 + 2 = 4
ASSUME Two
ASSUME Sum
ASSUME Big
====
