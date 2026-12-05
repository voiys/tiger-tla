---------------------------- MODULE MapSmallTypeOK ----------------------------
\* A variable typed by a TypeOK set of a few functions on different domains packs as one of
\* them, whose DOMAIN is the domain of whichever it holds
EXTENDS Integers
VARIABLE f
Maps == {[i \in 0..0 |-> 1], [i \in 0..1 |-> 2], [i \in {1} |-> 3]}
Init == f \in Maps
Next == f' \in Maps
TypeOK == f \in Maps
Inv == /\ \A k \in DOMAIN f : f[k] > 0
       /\ (0 \in DOMAIN f) = (f /= [i \in {1} |-> 3])
       /\ DOMAIN f /= {}
=============================================================================
