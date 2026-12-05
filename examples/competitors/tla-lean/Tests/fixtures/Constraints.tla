---- MODULE Constraints ----
EXTENDS Naturals
VARIABLES x, y

Init == x = 0 /\ y = 0

Step ==
  \/ (x' = x + 1 /\ y' = y)
  \/ (x' = x /\ y' = y + 2)

StateBound == x <= 3 /\ y <= 4
ActionBound == (x' - x) + (y' - y) <= 2

\* Note: TLC checks INVARIANT on boundary successors even when CONSTRAINT excludes them from expansion.
TypeOK == x \in Nat /\ y \in Nat /\ y % 2 = 0
====
