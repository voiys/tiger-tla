-------------------------- MODULE MapSortInterval ---------------------------
\* a function TLC builds on an interval tests each key of a function as large an integer
\* when a sort orders them, so storing one beside a function on the model value m stops
\* it, though the two only differ when tested for equality; two functions on intervals
\* sort apart
EXTENDS Integers
CONSTANT m
VARIABLE f
Init == \/ f = [k \in {[j \in 2..2 |-> 0]} |-> 0]
        \/ f = [k \in {[j \in {m} |-> 0]} |-> 0]
InitInt == \/ f = [k \in {[j \in 2..2 |-> 0]} |-> 0]
           \/ f = [k \in {[j \in 4..4 |-> 0]} |-> 0]
Next == f' = [k \in DOMAIN f \cup {[j \in 2..2 |-> 0]} |-> 0]
=============================================================================
