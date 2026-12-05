---- MODULE RecTailLoop ----
\* Tail recursion over a state variable: the generator lowers each call to a loop
\* that walks the parent pointers at run time instead of unrolling every path
EXTENDS Naturals
Nodes == 1..5
RECURSIVE Root(_, _)
Root(p, n) == IF p[n] = n THEN n ELSE Root(p, p[n])
RECURSIVE Depth(_, _, _)
Depth(p, n, d) == IF p[n] = n THEN d ELSE Depth(p, p[n], d + 1)
VARIABLE parent
Init == parent = [n \in Nodes |-> n]
Link(a, b) == /\ parent[a] = a /\ Root(parent, b) # a
              /\ parent' = [parent EXCEPT ![a] = b]
Next == \E a, b \in Nodes : Link(a, b)
Inv == \A n \in Nodes : parent[Root(parent, n)] = Root(parent, n) /\ Depth(parent, n, 0) < 5
====
