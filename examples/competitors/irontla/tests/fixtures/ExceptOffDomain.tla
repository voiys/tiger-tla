---------------- MODULE ExceptOffDomain ----------------
VARIABLE x
Init == x = [a |-> 1]
Next == x' = [x EXCEPT !.b = 7]
Spec == Init /\ [][Next]_x
Inv == x = [a |-> 1]
========================================================
