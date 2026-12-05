---- MODULE SymTableau ----
\* A ~> property under SYMMETRY: TLC checks its tableau against the concrete successor, here
\* x = b, not the orbit's stored state x = a. Over every state, a behavior that reaches the
\* loop with x = b never returns to start, which violates it
EXTENDS TLC
CONSTANTS a, b
VARIABLES x, phase
P == {a,b}
Init == x \in P /\ phase = "start"
Enter == phase = "start" /\ x' \in P /\ phase' = "loop"
Flip == phase = "loop" /\ x' \in P \ {x} /\ UNCHANGED phase
Next == Enter \/ Flip
Prop == (phase = "loop" /\ x = b) ~> (phase = "start")
Perms == Permutations(P)
====
