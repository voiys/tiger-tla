---- MODULE GuardedOps ----
\* A check inside \A, CHOOSE, a set filter or a set map over a runtime set holds only for
\* its members: x never holds 3, so the Asserts on 3 never fail. A module's own
\* AreConnectedIn is evaluated as written, not as the Graphs override
EXTENDS Naturals, FiniteSets, TLC
VARIABLES x, n
AreConnectedIn(a, b, G) == a # b
TypeOK == x \in SUBSET {1, 2, 3} /\ n \in 0..4
Init == x = {} /\ n = 0
Next == /\ n < 4
        /\ n' = n + 1
        /\ \/ x' = x \cup {1 + (n % 2)}
           \/ x' = x \ {1}
Every == \A y \in x : Assert(y # 3, "x holds 3")
Picked == x # {} => (CHOOSE y \in x : Assert(y # 3, "chose 3") /\ TRUE) \in {1, 2}
Kept == {y \in x : Assert(y # 3, "kept 3")} = x
Mapped == {Assert(y # 3, "mapped 3") : y \in x} \subseteq {TRUE}
Own == ~AreConnectedIn(n, n, [node |-> {n}, edge |-> {}])
====
