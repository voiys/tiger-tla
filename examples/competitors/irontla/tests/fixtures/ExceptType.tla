---------------- MODULE ExceptType ----------------
EXTENDS Naturals
VARIABLE x
Init == x = [a |-> "Done"]
Next == x' = [x EXCEPT !.a[1] = 7]
Spec == Init /\ [][Next]_x
Inv == TRUE
====================================================
