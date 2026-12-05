---- MODULE SymEdges ----
\* Down(a) and Down(b) both step back to the initial orbit, and TLC under SYMMETRY keeps only
\* the first of those transitions, so SF on Down(b) fails on every cycle of its graph and it
\* finds the property holds. A behavior that alternates Down(a) and Down(b) is fair and
\* violates it
EXTENDS TLC
CONSTANTS a, b
VARIABLES x, phase
P == {a, b}
Init == x \in P /\ phase = "start"
Up == phase = "start" /\ phase' = "loop" /\ UNCHANGED x
Down(p) == phase = "loop" /\ phase' = "start" /\ x' = p
Next == Up \/ \E p \in P : Down(p)
v == <<x, phase>>
Spec == Init /\ [][Next]_v /\ WF_v(Up) /\ \A p \in P : SF_v(Down(p))
Prop == <>[](phase = "start")
Perms == Permutations(P)
====
