---- MODULE ParamStateLive ----
\* Fairness the root states over C(a)!Send, an action of a parameterized instance whose
\* variable ch is substituted by the parameter c, passed the variables a and b
EXTENDS Naturals
VARIABLES a, b
C(c) == INSTANCE ParamChan WITH ch <- c, Max <- 2
vars == <<a, b>>
Init == C(a)!Init /\ C(b)!Init
Next == \/ C(a)!Send /\ C(b)!Idle
        \/ C(a)!Recv /\ C(b)!Send
        \/ C(b)!Recv /\ UNCHANGED a
Spec == Init /\ [][Next]_vars /\ WF_vars(C(a)!Send /\ C(b)!Idle)
Moves == <>(a > 0)
Back == []<>(b = 0)
====
