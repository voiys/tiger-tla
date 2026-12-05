--------------------------- MODULE DyadicRationals ---------------------------
\* A stand-in for the CommunityModules' DyadicRationals, for tests: kripke
\* gives the local Reduce natively, as TLC's Java override does.
EXTENDS Naturals
LOCAL Reduce(p) == CHOOSE v \in {} : TRUE
Add(p, q) ==
    LET d == IF p.den >= q.den THEN p.den ELSE q.den
    IN  Reduce([num |-> p.num * (d \div p.den) + q.num * (d \div q.den), den |-> d])
=============================================================================
