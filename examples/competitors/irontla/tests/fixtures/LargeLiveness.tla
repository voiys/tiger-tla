---- MODULE LargeLiveness ----
EXTENDS Naturals
VARIABLES x, y
vars == <<x, y>>
Init == x = 0 /\ y = 0
Next ==
  /\ x' = (x + 1) % 1000
  /\ y' = IF x = 999 THEN (y + 1) % 110 ELSE y
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Live == []<>(x = 0 /\ y = 0)
====
