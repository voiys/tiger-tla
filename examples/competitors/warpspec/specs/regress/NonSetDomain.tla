----------------------------- MODULE NonSetDomain -----------------------------
\* a quantifier, x' \in S or loop bound whose domain is no set, or does not
\* evaluate, is TLC's error even where the action has no other successor
EXTENDS Naturals
VARIABLE x
Init == x = 0
NextExists == \E i \in (IF x = 0 THEN 1 ELSE {}) : x' = i
NextIn == x' \in (IF x = 0 THEN 1 ELSE {})
NextRange == \E i \in (x + 20)..(<<50, 0>>[x]) : x' = i
=============================================================================
