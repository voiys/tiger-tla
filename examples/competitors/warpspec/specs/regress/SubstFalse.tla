---- MODULE SubstFalse ----
EXTENDS Naturals
CONSTANT Flag
VARIABLE x
Init == x = 0
Next == x' = IF Flag THEN 1 - x ELSE x
Inv == Flag = FALSE => x = 0
====
