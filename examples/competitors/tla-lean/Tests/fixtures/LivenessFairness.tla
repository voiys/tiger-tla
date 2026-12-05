---- MODULE LivenessFairness ----
EXTENDS Naturals
VARIABLE x

Init == x = 0
Step == x' = IF x < 3 THEN x + 1 ELSE 3
Next == Step

FairSpec == Init /\ [][Next]_x /\ WF_x(Step)
UnfairSpec == Init /\ [][Next]_x

ReachesThree == <>(x = 3)
====
