---------------------------- MODULE Filters ----------------------------
\* Set filters as TLC's SetPredValue: membership tested without making
\* the set (over an infinite set, over one too large to want made), a
\* filter over a description inside a function set, counted, compared,
\* and kept in a variable.
EXTENDS Naturals, FiniteSets

VARIABLES x, y

Evens   == {n \in Nat : n % 2 = 0}
Singles == {s \in SUBSET (1..12) : Cardinality(s) = 1}
Caps    == [{1, 2} -> {n \in Nat : n > 0}]

Init == x = 0 /\ y = {s \in SUBSET {1, 2} : 1 \in s}
Next == x' = (x + 2) % 8 /\ y' = y
Spec == Init /\ [][Next]_<<x, y>>

TypeOK  == x \in Evens
NotOdd  == x + 1 \notin Evens
Single  == x = 0 \/ {x} \in Singles
Capped  == [i \in {1, 2} |-> x + i] \in Caps
Counted == Cardinality({s \in SUBSET (1..4) : 2 \in s}) = 8
Same    == {s \in SUBSET (1..2) : TRUE} = SUBSET (1..2)
Kept    == y = {{1}, {1, 2}}
======================================================================
