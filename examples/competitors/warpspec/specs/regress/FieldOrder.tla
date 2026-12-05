---- MODULE FieldOrder ----
\* TLC compares aaaField first, as it read that name first, and stops on x against "s"
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == [aaaField |-> <<x, 0>>, zzzField |-> 0] # [aaaField |-> <<"s", 1>>, zzzField |-> 1]
====
