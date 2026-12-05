---- MODULE MixedKindLeaf ----
\* A leaf Init gives an integer, which Next later sets to a string or a set, is typed as an
\* enum of all of them, and a function whose values start as a string takes integers,
\* tuples and records through EXCEPT
EXTENDS Naturals
VARIABLES f, g
Init == f = [i \in {1, 2} |-> "x"] /\ g = [i \in {1, 2} |-> 0]
Next == \E i \in {1, 2} :
          \/ f' = [f EXCEPT ![i] = 1] /\ g' = [g EXCEPT ![i] = "on"]
          \/ f' = [f EXCEPT ![i] = <<i>>] /\ g' = g
          \/ f' = [f EXCEPT ![i] = [k |-> i]] /\ g' = [g EXCEPT ![3 - i] = {}]
====
