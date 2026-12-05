---- MODULE LargeConst ----
\* Constant sets of more than 4,096 values: ranges and record sets used as domains, in
\* membership tests, counted and chosen from, with runtime values tested against them
EXTENDS Naturals, FiniteSets
VARIABLES x, r
Big == [from : 1..100, to : 1..100]
Wide == 1..10000
TypeOK == /\ x \in Wide
          /\ r \in Big
Init == /\ x \in 9995..10000
        /\ r = [from |-> 1, to |-> 1]
Next == \/ /\ x > 5000
           /\ x' = x - 4999
           /\ UNCHANGED r
        \/ /\ r.from < 4
           /\ r' = [from |-> r.from + 1, to |-> (x % 100) + 1]
           /\ UNCHANGED x
Inv == /\ Cardinality(Wide) = 10000
       /\ Cardinality(Big) = 10000
       /\ x \in Wide /\ r \in Big
       /\ \E e \in Big : e.from = 2 /\ e.to = 100
       /\ [from |-> r.to, to |-> r.from] \in Big
       /\ (CHOOSE e \in Big : e.from = 3 /\ e.to = 7).to = 7
       /\ (CHOOSE y \in Wide : y > 9998) = 9999
       /\ x + 1 \in 1..10001
       /\ Cardinality({e \in Big : e.from = 1}) = 100
====
