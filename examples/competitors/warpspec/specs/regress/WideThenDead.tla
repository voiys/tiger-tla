---- MODULE WideThenDead ----
\* x = 0 steps to five states, more than a level table of four slots holds; x = 1, after
\* it in the same level, deadlocks. A spilling search with --slots 4 fills its table first
\* and still reports the deadlock, as the plain search does
EXTENDS Naturals
VARIABLE x

Init == x \in {0, 1}
Next == x = 0 /\ x' \in 2..6

\* WideThenDeadInit.cfg: the first initial state fails it
NonZero == x # 0

\* WideThenDeadNext.cfg: every successor of x = 0 fails it, so the states a full table kept
\* still report it
Small == x < 2
====
