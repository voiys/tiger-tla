---- MODULE PrunedVariant ----
\* The successor Bound prunes holds a record of the other shape of a union of record sets,
\* which the generator packs as a variant record: TLC checks Inv on it, and the trace ends in
\* it with the record printed with only the fields its shape has
EXTENDS Naturals
VARIABLES m, x

Msg == [t : {"a"}] \cup [t : {"b"}, q : Nat]
TypeOK == m \in Msg /\ x \in 0..3
Init == m = [t |-> "a"] /\ x = 0
Next == x' = x + 1 /\ m' = IF x = 1 THEN [t |-> "b", q |-> x] ELSE [t |-> "a"]
Bound == x <= 1
Inv == m.t = "a"
====
