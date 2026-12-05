---- MODULE InvKindClashLater ----
\* TLC checks First before Later on each state, so First's violation on the initial state is
\* what it reports, though Later would stop it there
VARIABLE x
Init == x = 0
Next == UNCHANGED x
First == x # 0
Later == x # "s"
====
