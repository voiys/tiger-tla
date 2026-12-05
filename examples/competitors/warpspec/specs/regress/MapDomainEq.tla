----------------------------- MODULE MapDomainEq -----------------------------
\* Two sets of one size compare their members in order, so a map's domain compared with a
\* set of values of another kind is TLC's error; sets of two sizes are unequal at once
EXTENDS Integers
VARIABLE f
Init == f \in {<<>>, [i \in {0} |-> 1]}
Next == UNCHANGED f
Holds == DOMAIN f /= {"a", "b"}
Clash == DOMAIN f /= {"a"}
=============================================================================
