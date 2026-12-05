---- MODULE SparseComp ----
\* Set filters {x \in s : P} and set maps {f(x) : x \in s} over runtime sets: over a
\* sparse set of records from a 10,000-value universe, over a bitset, chained, as
\* quantifier and CHOOSE domains, counted, and assigned to primed variables
EXTENDS Naturals, FiniteSets
VARIABLES s, d, k
Msg == [from : 1..100, to : 1..100]
TypeOK == /\ s \subseteq Msg
          /\ Cardinality(s) <= 4
          /\ d \subseteq 1..8
          /\ k \in 0..4
Init == /\ s = {[from |-> 1, to |-> 2], [from |-> 3, to |-> 99]}
        /\ d = {1, 3}
        /\ k = 0
Turn == /\ k < 4
        /\ k' = k + 1
        /\ s' = {[from |-> m.to, to |-> m.from] : m \in s} \cup {m \in s : m.from > 1}
        /\ d' = {x + 1 : x \in {y \in d : y < 7}} \cup {(m.from % 8) + 1 : m \in s}
Drop == /\ \E m \in s : m.from < m.to
        /\ s' = {m \in s : ~(m.from < m.to)}
        /\ d' = {x \in d : x \in {(m.to % 8) + 1 : m \in s}}
        /\ UNCHANGED k
Next == Turn \/ Drop
Inv == /\ Cardinality({m \in s : m.from < m.to}) <= Cardinality(s)
       /\ \A x \in {m.to : m \in s} : x \in 1..100
       /\ s # {} => \E m \in s : m.from + m.to > 0
       /\ {m \in {r \in s : r.from > 0} : m.to > 0} = s
       /\ {m.from * 100 + m.to : m \in s} \subseteq 101..10100
       /\ s # {} => (CHOOSE x \in {m.from * 100 + m.to : m \in s} : TRUE) \in 101..10100
       /\ Cardinality({m.from * 100 + m.to : m \in s}) = Cardinality(s)
       /\ {x \in d : x > 4} \cup {x \in d : x <= 4} = d
       /\ \A x \in {2 * y : y \in d} : x % 2 = 0
Few == Cardinality(d) < 4
====
