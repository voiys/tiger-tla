---- MODULE AnyEq ----
\* TLC compares Any with no value, itself included, so this ASSUME fails to evaluate
EXTENDS TLC
VARIABLE x
ASSUME Any = Any
Init == x = 0
Next == UNCHANGED x
====
