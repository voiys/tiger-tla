---- MODULE SpillAllPruned ----
\* Init's only state is one CONSTRAINT prunes, and TLC still finds Inv violated on it, so a
\* search with no initial state left to expand must report it too
EXTENDS Naturals
VARIABLE x
Init == x = 1
Next == x' \in 0..2
Keep == x \in {0, 2}
Inv == x # 1
====
