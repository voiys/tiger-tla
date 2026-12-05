---- MODULE SymReplay ----
\* Hold and Change both step between the orbits of L and R; a lasso rebuilt from the orbits
\* can take Hold forever, which WF on Change forbids. The behavior that violates the property
\* takes Change around the cycle
EXTENDS TLC
CONSTANTS a, b
VARIABLES x, phase
P == {a, b}
v == <<x, phase>>
Init == x \in P /\ phase = "start"
Enter == phase = "start" /\ phase' = "L" /\ UNCHANGED x
Cross == phase \in {"L", "R"} /\ phase' = (IF phase = "L" THEN "R" ELSE "L")
Hold == Cross /\ UNCHANGED x
Change == Cross /\ x' \in P \ {x}
Next == Enter \/ Hold \/ Change
Spec == Init /\ [][Next]_v /\ WF_v(Enter) /\ WF_v(Change)
Prop == []<>(phase = "start")
Perms == Permutations(P)
====
