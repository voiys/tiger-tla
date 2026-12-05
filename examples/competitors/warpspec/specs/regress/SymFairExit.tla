---- MODULE SymFairExit ----
\* The orbits of L and R hold states with different x, so a cycle of orbits has a state
\* where each Exit(p) is disabled, yet every behavior keeps x and so keeps Exit(x) enabled:
\* WF ends each one. TLC under SYMMETRY reports a violation; without it the property holds
EXTENDS TLC
CONSTANTS a, b
VARIABLES x, phase
P == {a, b}
v == <<x, phase>>
Init == x \in P /\ phase = "start"
EnterL == phase = "start" /\ phase' = "L" /\ UNCHANGED x
EnterR == phase = "start" /\ phase' = "R" /\ x' \in P \ {x}
Enter == EnterL \/ EnterR
Toggle == phase \in {"L", "R"} /\ phase' = (IF phase = "L" THEN "R" ELSE "L") /\ UNCHANGED x
Exit(p) == x = p /\ phase \in {"L", "R"} /\ phase' = "done" /\ UNCHANGED x
Next == Enter \/ Toggle \/ \E p \in P : Exit(p)
Spec == Init /\ [][Next]_v /\ WF_v(Enter) /\ \A p \in P : WF_v(Exit(p))
Prop == []<>(phase = "done")
Perms == Permutations(P)
====
