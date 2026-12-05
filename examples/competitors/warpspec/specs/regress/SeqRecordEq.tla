---- MODULE SeqRecordEq ----
EXTENDS Naturals, Sequences
\* TLC stops on comparing a sequence with a record of its length, here at the third state,
\* though not at a sequence of another length
VARIABLE x
Init == x = <<>>
Next == x' = IF Len(x) < 3 THEN Append(x, "a") ELSE x
Inv == x # [a |-> 1, b |-> 2]
====
