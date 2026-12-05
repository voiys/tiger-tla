------------------------------ MODULE SimLive ------------------------------
\* Temporal properties checked on each simulated trace, as TLC: a cycle
\* the trace closes, and a property that holds on every trace.
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 4
Spec == Init /\ [][Next]_x /\ WF_x(Next)
Holds == []<>(x = 0)
Fails == <>[](x = 0)
=============================================================================
