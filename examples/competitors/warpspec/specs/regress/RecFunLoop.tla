---- MODULE RecFunLoop ----
\* Recursive function definitions over a state variable, one building a sequence
\* with \o and one a set with \cup, each lowered to a loop
EXTENDS Naturals, Sequences, FiniteSets
Nodes == 1..5
VARIABLE parent
path[n \in Nodes] == IF parent[n] = n THEN <<n>> ELSE path[parent[n]] \o <<n>>
anc[n \in Nodes] == IF parent[n] = n THEN {} ELSE {parent[n]} \cup anc[parent[n]]
Init == parent = [n \in Nodes |-> n]
Link(a, b) == /\ parent[a] = a /\ path[b][1] # a
              /\ parent' = [parent EXCEPT ![a] = b]
Next == \E a, b \in Nodes : Link(a, b)
Inv == \A n \in Nodes : /\ path[n][Len(path[n])] = n
                        /\ Len(path[n]) = 1 + Cardinality(anc[n])
                        /\ n \notin anc[n]
                        /\ path[n][1] \notin anc[path[n][1]]
====
