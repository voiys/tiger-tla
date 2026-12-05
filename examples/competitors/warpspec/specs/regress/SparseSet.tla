---- MODULE SparseSet ----
\* Sets of records over a universe of 10,000 messages pack as sorted lists of at most
\* Cardinality(...) + 1 members, not as 10,000-bit bitsets; union, difference,
\* membership, equality, subset, \E, CHOOSE and counting run on those lists
EXTENDS Naturals, FiniteSets
VARIABLES sent, seen, n
Msg == [from : 1..100, to : 1..100]
Pick == {[from |-> 1, to |-> 2], [from |-> 7, to |-> 3], [from |-> 50, to |-> 50],
         [from |-> 100, to |-> 99]}
TypeOK == /\ sent \subseteq Msg
          /\ Cardinality(sent) <= 3
          /\ seen \in SUBSET Msg
          /\ Cardinality(seen) <= 4
          /\ n \in 0..6
Init == /\ sent = {}
        /\ seen = {[from |-> 3, to |-> 4]}
        /\ n = 0
Send(m) == /\ m \notin sent
           /\ Cardinality(sent) < 3
           /\ sent' = sent \cup {m}
           /\ UNCHANGED <<seen, n>>
Recv == \E m \in sent :
          /\ sent' = sent \ {m}
          /\ seen' = IF Cardinality(seen) < 4 THEN seen \cup {m} ELSE seen
          /\ n' = IF n < 6 THEN n + 1 ELSE n
Flip == /\ sent # {}
        /\ LET m == CHOOSE x \in sent : \A y \in sent : x.from <= y.from
           IN sent' = (sent \ {m}) \cup {[from |-> m.to, to |-> m.from]}
        /\ UNCHANGED <<seen, n>>
Forget == /\ seen \cap sent # {}
          /\ seen' = seen \ sent
          /\ UNCHANGED <<sent, n>>
Next == (\E m \in Pick : Send(m)) \/ Recv \/ Flip \/ Forget
Inv == /\ \A m \in sent : m \in Msg /\ m.from \in 1..100
       /\ (sent = {}) = (Cardinality(sent) = 0)
       /\ sent \cap seen \subseteq seen
       /\ (sent \ seen) \cup (sent \cap seen) = sent
       /\ (\E m \in sent : m.from = m.to) => [from |-> 50, to |-> 50] \in sent
       /\ sent = seen => Cardinality(sent) = Cardinality(seen)
       /\ seen # {}
Small == n < 4
====
