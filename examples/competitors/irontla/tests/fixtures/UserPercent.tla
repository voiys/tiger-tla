---- MODULE UserPercent ----
EXTENDS Naturals
LOCAL a %% b == IF a % b = 0 THEN b ELSE a % b
VARIABLE x
Init == x = 5 %% 3
Next == x' = x
Inv == x = 2 /\ 6 %% 3 = 3
====
