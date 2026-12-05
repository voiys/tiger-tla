---- MODULE UnionOverflow ----
\* a union of runtime records built from the initial state, which once overflowed the
\* encoding. TLC: 2 states, TypeOK holds (the new records have e = 2 and e = 1).
EXTENDS Naturals
VARIABLES d, f, msgs
TypeOK == /\ d \in 0..2
          /\ f \subseteq 1..2
          /\ msgs \subseteq [k : {"np","fl"}, e : 1..2]
Init == d = 2 /\ f = {1} /\ msgs = {}
Next == /\ msgs = {}
        /\ msgs' = {[k |-> "np", e |-> d]} \cup {[k |-> "fl", e |-> x] : x \in f}
        /\ UNCHANGED << d, f >>
====
