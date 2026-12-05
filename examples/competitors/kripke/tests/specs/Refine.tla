---------------------------- MODULE Refine ----------------------------
\* A refinement checked as a property through an instance's
\* substitution (`Refines == A!Spec`): its initial predicate and its
\* `[][Next]_c`, as TLC divides it; the wrap-around step violates it.
EXTENDS Naturals

VARIABLE x

Up   == x < 6 /\ x' = x + 2
Back == x = 6 /\ x' = 0
Init == x = 0
Spec    == Init /\ [][Up]_x
Wrapped == Init /\ [][Up \/ Back]_x

A == INSTANCE RefineAbs WITH c <- x \div 2
Refines == A!Spec
======================================================================
