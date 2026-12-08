---- MODULE Issue31 ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 1 /\ x' = x + 1
Spec == Init /\ [][Next]_x
F0(v) == v + 1
F1(v) == LET t == F0(v) IN IF t = t /\ t = t THEN t ELSE 0
F2(v) == LET t == F1(v) IN IF t = t /\ t = t THEN t ELSE 0
F3(v) == LET t == F2(v) IN IF t = t /\ t = t THEN t ELSE 0
F4(v) == LET t == F3(v) IN IF t = t /\ t = t THEN t ELSE 0
F5(v) == LET t == F4(v) IN IF t = t /\ t = t THEN t ELSE 0
F6(v) == LET t == F5(v) IN IF t = t /\ t = t THEN t ELSE 0
F7(v) == LET t == F6(v) IN IF t = t /\ t = t THEN t ELSE 0
F8(v) == LET t == F7(v) IN IF t = t /\ t = t THEN t ELSE 0
F9(v) == LET t == F8(v) IN IF t = t /\ t = t THEN t ELSE 0
F10(v) == LET t == F9(v) IN IF t = t /\ t = t THEN t ELSE 0
F11(v) == LET t == F10(v) IN IF t = t /\ t = t THEN t ELSE 0
F12(v) == LET t == F11(v) IN IF t = t /\ t = t THEN t ELSE 0
PropUnprimed == [][F12(x) >= 0]_x
PropPrimed   == [][F12(x') >= 0]_x
====
