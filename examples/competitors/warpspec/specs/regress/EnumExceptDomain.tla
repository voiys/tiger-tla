---- MODULE EnumExceptDomain ----
EXTENDS Integers
CONSTANT NULL
VARIABLE x

Init == x = NULL
Next == x' \in {[a |-> 1], [b |-> 2]}
Inv == IF x = NULL THEN TRUE ELSE
       IF x = [a |-> 1] THEN [x EXCEPT !.a = @ + 1] = [a |-> 2]
       ELSE [x EXCEPT !.a = @ + 1] = x
====
