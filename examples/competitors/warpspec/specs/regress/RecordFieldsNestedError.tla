---- MODULE RecordFieldsNestedError ----
\* each field compares <<x, 0>> with <<"s", 1>>: TLC stops on the first elements in either
\* field order, before it reaches the second elements, which differ
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == [a |-> <<x, 0>>, b |-> <<x, 0>>] # [a |-> <<"s", 1>>, b |-> <<"s", 1>>]
====
