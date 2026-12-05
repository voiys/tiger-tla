---- MODULE LoopCounts ----
\* Fork counts a loop or a reused value could get wrong: a counted \E over two bounds
\* counts every pair of witnesses, a LET function applied to a looped value forks as it
\* does for each constant, ENABLED evaluates an operator over primed variables afresh, and
\* a loop body with a function over a runtime domain still unrolls
EXTENDS Naturals
VARIABLES n, x, s
TypeOK == n \in 0..9 /\ x \in 0..9 /\ s \in SUBSET {1, 2}
Init == n = 9 /\ x = 0 /\ s = {1, 2}
P == x' = 1
Pairs == /\ \E i \in s, j \in {1, 2} : TRUE
         /\ x' = (x + 1) % 10
         /\ UNCHANGED <<n, s>>
LetFn == /\ \E k \in 0..n :
              /\ LET F[i \in 0..9] == (i >= 0) \/ (i <= n) IN F[k]
              /\ x' = k
         /\ UNCHANGED <<n, s>>
Enab == /\ x' = 1
        /\ P = TRUE
        /\ (ENABLED (x' = 0 /\ P = TRUE)) = TRUE
        /\ UNCHANGED <<n, s>>
DynDom == /\ \E k \in 0..n : x' = [i \in 0..k |-> i % 2][k]
          /\ UNCHANGED <<n, s>>
Next == Pairs \/ LetFn \/ Enab \/ DynDom
====
