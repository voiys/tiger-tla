---- MODULE FunctionDomainsPass ----
EXTENDS TLC
\* A function on strings is no record to TLC, so it is unequal to a tuple of another size,
\* and an untyped model value is unequal to an integer key
CONSTANT M
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == ("a" :> x) # <<1, 2>> /\ (M :> x) # (2 :> 1)
====
