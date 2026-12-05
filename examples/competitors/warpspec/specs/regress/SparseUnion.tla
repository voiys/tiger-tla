---- MODULE SparseUnion ----
\* UNION of runtime sets: images of a sparse set of records under a map, unioned into a
\* sparse set of integers from 1..10000, in Next and in invariants
EXTENDS Naturals, FiniteSets
VARIABLES s, t
Msg == [from : 1..100, to : 1..100]
TypeOK == /\ s \subseteq Msg /\ Cardinality(s) <= 4
          /\ t \subseteq 1..10000 /\ Cardinality(t) <= 8
Init == /\ s = {[from |-> 1, to |-> 2]}
        /\ t = {}
Next == /\ Cardinality(s) < 4
        /\ \E m \in s : s' = s \cup {[from |-> m.to, to |-> ((m.from * 3) % 100) + 1]}
        /\ t' = UNION {{m.from * 100 + m.to, m.to} : m \in s}
Inv == /\ UNION {{m.from} : m \in s} \subseteq 1..100
       /\ Cardinality(UNION {{m} : m \in s}) = Cardinality(s)
       /\ UNION {{x} : x \in t} = t
       /\ UNION {t, {1}} \subseteq 1..10000
====
