---- MODULE LiveStrong ----
\* Hit is enabled only while x = 1, which Toggle keeps flipping: weak fairness of Hit lets
\* Toggle starve it, strong fairness does not
EXTENDS Naturals
VARIABLE x, hit

Init == x = 0 /\ hit = FALSE
Toggle == ~hit /\ x' = 1 - x /\ UNCHANGED hit
Hit == x = 1 /\ ~hit /\ hit' = TRUE /\ UNCHANGED x
Next == Toggle \/ Hit
vars == <<x, hit>>

Weak == Init /\ [][Next]_vars /\ WF_vars(Toggle) /\ WF_vars(Hit)
Strong == Init /\ [][Next]_vars /\ WF_vars(Toggle) /\ SF_vars(Hit)
\* without Toggle's fairness x may stay 0 forever, where Hit is never enabled
StrongOnly == Init /\ [][Next]_vars /\ SF_vars(Hit)

EventuallyHit == <>hit
====
