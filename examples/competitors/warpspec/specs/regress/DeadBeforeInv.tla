---- MODULE DeadBeforeInv ----
\* x = 1 deadlocks one step from the start and x = 2 steps to x = 3, which fails Inv two
\* steps from the start; both turn up expanding the same level, and the deadlock's trace is
\* the shorter, as TLC, which expands x = 1 first, reports it
VARIABLE x
Init == x = 0
Next == \/ x = 0 /\ x' \in {1, 2}
        \/ x = 2 /\ x' = 3
Inv == x # 3
====
