---- MODULE ViewLatePair ----
\* Under a VIEW of x \div 2, x = 0 steps to x = 1 in its own view, which TLC has explored by
\* then: it expands the tableau node Response reaches there from x = 1, whose step goes to
\* x = 3, not from x = 0, so Response holds. The graph of views holds only x = 0's steps
EXTENDS Integers
VARIABLE x
Init == x = 0
Step == x' = CASE x = 0 -> 1 [] x = 1 -> 3 [] OTHER -> x
Spec == Init /\ [][Step]_x /\ WF_x(Step)
V == x \div 2
Response == (x = 1) ~> (x = 3)
====
