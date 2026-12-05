---------------------------- MODULE MapEmptyBag ----------------------------
\* A bag that starts as <<>>, the empty function, and gains string keys in Next: the keys
\* Next stores make it a map rather than a sequence
EXTENDS Naturals, TLC
VARIABLE bag
Init == bag = <<>>
Add(m) == /\ m \notin DOMAIN bag
          /\ bag' = [k \in DOMAIN bag \cup {m} |-> IF k = m THEN 1 ELSE bag[k]]
Bump(m) == /\ m \in DOMAIN bag
           /\ bag[m] < 3
           /\ bag' = [bag EXCEPT ![m] = @ + 1]
Next == (\E m \in {"a", "b"} : Add(m) \/ Bump(m)) \/ UNCHANGED bag
Inv == \A m \in DOMAIN bag : bag[m] \in 1..3
=============================================================================
