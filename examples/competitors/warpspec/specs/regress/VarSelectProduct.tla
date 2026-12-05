---- MODULE VarSelectProduct ----
EXTENDS Integers
CONSTANT NULL
VARIABLES x, b

Init == x = NULL /\ b \in BOOLEAN
Next == /\ UNCHANGED b
        /\ \E k \in 0..64 : x' = [f |-> k, g |-> k]
Inv == ((IF b THEN x ELSE <<>>) = <<>>) = ~b
====
