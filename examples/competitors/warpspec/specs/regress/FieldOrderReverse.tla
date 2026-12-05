---- MODULE FieldOrderReverse ----
\* TLC compares zzzField first, as it read that name first, so the records differ before aaaField's error
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == [zzzField |-> 0, aaaField |-> <<x, 0>>] # [aaaField |-> <<"s", 1>>, zzzField |-> 1]
====
