---- MODULE GuardedCount ----
\* A primeless fork in an action is counted, not unrolled, and its checks are guarded as
\* TLC walks it: y.f is read only where y has field f, after the guard of a /\, inside
\* the taken arm of an IF or CASE, and on the right of => when its left side holds
EXTENDS Naturals
VARIABLES x, y
TypeOK == x \in {0, 1} /\ y \in {[g |-> 0], [f |-> 1]}
Init == x = 0 /\ y = [g |-> 0]
Step == \/ x = 0 /\ x' = 1 /\ y' = [f |-> 1]
        \/ x = 1 /\ x' = 0 /\ y' = [g |-> 0]
Stay == /\ \/ (x = 1 /\ y.f = 1)
           \/ (IF x = 1 THEN y.f = 2 ELSE x = 0)
           \/ (CASE x = 1 -> y.f = 1 [] OTHER -> FALSE)
           \/ ((x = 1) => (y.f # 1))
        /\ UNCHANGED <<x, y>>
Next == Step \/ Stay
====
