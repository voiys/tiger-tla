---- MODULE SeqRecordLeft ----
EXTENDS Naturals, Sequences
\* TLC asks the left side of `=`, here the tuple, whose record stops on the sequence's
\* element `<<1, 2>>`, as it is no record; asked first, `<<1, 2>>` finds the sizes differ
VARIABLE x
Init == x = <<>>
Next == x' = IF Len(x) < 1 THEN Append(x, <<1, 2>>) ELSE x
Inv == <<[a |-> 0]>> # x
====
