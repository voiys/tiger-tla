---- MODULE RecordFieldsBothErrorNext ----
\* both fields come to hold a string, which TLC stops on comparing with an integer in
\* either field order; before that both differ without an error
VARIABLE x
Init == x = [a |-> 1, z |-> 1]
Next == x' = [a |-> "s", z |-> "t"]
Inv == x # [a |-> 2, z |-> 2]
====
