---- MODULE EnumExceptIndexEffect ----
EXTENDS Integers, TLC
CONSTANT NULL
VARIABLES x, tag

Init == x = NULL /\ tag = 0
Next == \/ x' = <<1>> /\ tag' = 1
        \/ x' = [f |-> 1] /\ tag' = 2

Index(n) == IF TLCSet(1, TLCGet(1) + 1) THEN n ELSE 0
Inv == IF tag = 1
       THEN /\ TLCSet(1, 0)
            /\ [x EXCEPT ![Index(tag)] = 2] = <<2>>
            /\ TLCGet(1) = 2
       ELSE TRUE
====
