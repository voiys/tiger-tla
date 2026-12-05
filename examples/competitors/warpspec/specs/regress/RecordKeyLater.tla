---- MODULE RecordKeyLater ----
\* TLC compares two records' field names before any value, so bb against cc makes them
\* unequal and the values that would stop it, <<"s">> and <<0>>, are never compared
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == [aa |-> <<"s">>, bb |-> x] # [aa |-> <<0>>, cc |-> 0]
====
