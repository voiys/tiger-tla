---------------------------- MODULE AppendQueue ----------------------------
EXTENDS Naturals, Sequences, FiniteSets
VARIABLES q
vars == <<q>>
Init == q = <<1>>
Push == Len(q) < 3 /\ q' = Append(q, 2)
Next == Push \/ q' = q
Spec == Init /\ [][Next]_vars
Inv == TRUE
=========================================================================
