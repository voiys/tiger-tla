---- MODULE ShapeTupBool ----
EXTENDS Integers, Sequences
VARIABLE x
Init == x = <<TRUE, FALSE>>
Next == x' = <<TRUE, FALSE, FALSE>>
Spec == Init /\ [][Next]_x
Inv == TRUE
====
