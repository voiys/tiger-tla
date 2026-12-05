---- MODULE SparseEqClass ----
\* Sparse sets of integers and of records are never equal; TLC finds sets of different
\* sizes unequal at once, and stops comparing an integer with a record at one size
EXTENDS Naturals
VARIABLES a, b
Init == a = {1, 2} /\ b = {[x |-> 1]}
Next == a' = {1} /\ UNCHANGED b
TypeOK == /\ a \subseteq 0..9999
          /\ b \subseteq [x : 0..9999]
Inv == a # b
====
