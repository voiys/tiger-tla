---- MODULE MC_EWD998_big ----
\* EWD998 under wider StateConstraint bounds: counter <= 4, pending <= 4, token.q <= 12
EXTENDS EWD998

BigConstraint ==
  /\ \A i \in Node : counter[i] <= 4 /\ pending[i] <= 4
  /\ token.q <= 12

\* pending <= 5, 2127805446 states at N = 4 (hand-compiled GPU kernel), for the size test
P5Constraint ==
  /\ \A i \in Node : counter[i] <= 4 /\ pending[i] <= 5
  /\ token.q <= 12
====
