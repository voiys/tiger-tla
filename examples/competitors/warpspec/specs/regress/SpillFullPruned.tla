---- MODULE SpillFullPruned ----
\* The initial state's 65 successors overflow a small level table, and the one
\* ACTION_CONSTRAINT prunes fails Inv: a search that runs out of room on that state must still
\* report Inv, as TLC does
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' \in 0..64
Keep == x' # 64
TypeOK == x \in 0..64
Inv == x # 64
====
