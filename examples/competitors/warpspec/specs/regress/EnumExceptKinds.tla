-------------------------- MODULE EnumExceptKinds --------------------------
(* x is NULL, a tuple or a record by turns: EXCEPT on it updates whichever  *)
(* function it holds where the invariant reaches it                          *)
EXTENDS Integers
CONSTANT NULL
VARIABLES x, tag

Init == x = NULL /\ tag = 0
Next == \/ x' = <<1>> /\ tag' = 1
        \/ x' = [f |-> 1] /\ tag' = 2

Inv == IF tag = 1 THEN [x EXCEPT ![1] = 2] = <<2>>
       ELSE IF tag = 2 THEN [x EXCEPT !.f = @ + 1] = [f |-> 2]
       ELSE TRUE
=============================================================================
