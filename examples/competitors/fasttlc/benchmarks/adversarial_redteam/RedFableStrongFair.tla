---- MODULE RedFableStrongFair ----
EXTENDS Integers
VARIABLES pc, done
vars == <<pc, done>>
Set(v) == ~done /\ pc = v /\ pc' = 1 - v /\ done' = done
Toggle == \E v \in 0..1 : Set(v)
Go == pc = 1 /\ ~done /\ done' = TRUE /\ pc' = pc
Fin == done /\ UNCHANGED vars
Init == pc = 0 /\ done = FALSE
Next == Toggle \/ Go \/ Fin
Spec == Init /\ [][Next]_vars /\ WF_vars(Toggle) /\ SF_vars(Go)
Eventually == <>done
Stable == <>[]done
Leads == (pc = 0) ~> done
Recur == []<>(pc = 1)
EnParam == []((ENABLED <<Set(0)>>_vars) <=> (pc = 0 /\ ~done))
EnGo == []((ENABLED Go) => (pc = 1))
====
