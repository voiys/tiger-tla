---- MODULE ViewedSymmetric ----
\* VIEW with SYMMETRY: TLC evaluates the view of the least of a state's
\* images under the permutations (variables compared in order, by its value
\* ordering), so a view that names one element of P sees which image that is.
EXTENDS Naturals, TLC
CONSTANT P
VARIABLES x, y, owner, step
First == CHOOSE p \in P : TRUE
Init == x = First /\ y = First /\ owner = [p \in P |-> 0] /\ step = 0
Next == /\ step < 3
        /\ step' = step + 1
        /\ \E p, q \in P, k \in 1..2 :
              /\ x' = p /\ y' = q
              /\ owner' = [owner EXCEPT ![p] = k]
ViewOwner == <<owner[First], step>>
ViewXY == <<x = First, y = First>>
Sym == Permutations(P)
====
