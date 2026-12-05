---- MODULE SparseEmptyEq ----
\* Sets whose members TLC refuses to compare are unequal unless both are empty, for two
\* sparse sets and for a sparse set and a bitset alike
EXTENDS Naturals
VARIABLES a, b, c
Init == a = {} /\ b = {} /\ c = {}
Next == a' = {1, 2} /\ b' = {[x |-> 1]} /\ c' = {TRUE}
TypeOK == /\ a \subseteq 0..9999
          /\ b \subseteq [x : 0..9999]
          /\ c \subseteq BOOLEAN
Inv == /\ (a = b) = (a = {} /\ b = {})
       /\ (a = c) = (a = {} /\ c = {})
====
