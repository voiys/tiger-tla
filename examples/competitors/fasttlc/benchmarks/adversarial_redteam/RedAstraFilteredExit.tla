---- MODULE RedAstraFilteredExit ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == (x' = 1) \/ (x' = 2)
StateOK == x # 1
EdgeOK == x' # 2
====
