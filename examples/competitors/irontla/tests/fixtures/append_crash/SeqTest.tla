---------------------------- MODULE SeqTest ----------------------------
EXTENDS Naturals, Sequences
VARIABLES q
vars == <<q>>
Init == q = <<1>>
Push == Cardinality(q) < 3 /\ q' = Append(q, 2)
Next == Push \/ q' = q
Spec == Init /\ [][Next]_vars
Inv == TRUE
=========================================================================
