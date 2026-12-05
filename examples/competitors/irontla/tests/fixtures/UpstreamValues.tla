---- MODULE UpstreamValues ----
EXTENDS Naturals, Sequences, FiniteSets
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == /\ {} \notin (SUBSET {1, 2} \ {{}})
       /\ <<1, 2, 3>> \in {1} \X {2} \X {3}
       /\ <<<<1, 2>>, 3>> \in ({1} \X {2}) \X {3}
       /\ <<1, <<2, 3>>>> \in {1} \X ({2} \X {3})
       /\ [i \in 1..2 |-> i] \o <<3>> = <<1, 2, 3>>
       /\ Head([i \in 1..2 |-> i]) = 1
       /\ Tail([i \in 1..2 |-> i]) = <<2>>
====
