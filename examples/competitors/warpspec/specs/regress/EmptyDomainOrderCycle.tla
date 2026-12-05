---- MODULE EmptyDomainOrderCycle ----
EXTENDS Naturals, FiniteSets
VARIABLE x
NoClients == [{} -> Nat]
TwoClientStates == [{1} -> {0, 1}]
ThreeClientStates == {<<0>>, <<1>>, <<2>>}
Initializers == {NoClients, TwoClientStates} \cup {ThreeClientStates, NoClients}
Init == x = 0
Next == x' \in (IF Cardinality(Initializers) = 3 THEN {0} ELSE {0, 1})
====
