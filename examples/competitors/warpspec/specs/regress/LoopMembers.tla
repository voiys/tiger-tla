---- MODULE LoopMembers ----
\* An action's \E over a set whose universe holds 300 members walks them in a loop, and
\* so does the ENABLED its weak fairness asks for, past the 256 candidates either unrolls
EXTENDS Naturals, FiniteSets
VARIABLES msgs, got
vars == <<msgs, got>>
Init == msgs = {} /\ got = 0
Send == msgs = {} /\ \E k \in 1..300 : msgs' = {k} /\ UNCHANGED got
Recv == \E m \in msgs : msgs' = msgs \ {m} /\ got' = (got + m) % 7
Next == Send \/ Recv
Spec == Init /\ [][Next]_vars /\ WF_vars(Recv)
Unfair == Init /\ [][Next]_vars
Drains == []<>(msgs = {})
====
