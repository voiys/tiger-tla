---- MODULE ModelKeyTuple ----
EXTENDS TLC
\* TLC compares a tuple's indices with a function's keys of its size, and stops on one
\* that is no integer, an untyped model value included
CONSTANT M
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == (M :> x) # <<1>>
====
