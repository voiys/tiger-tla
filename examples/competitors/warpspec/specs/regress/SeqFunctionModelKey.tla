---- MODULE SeqFunctionModelKey ----
EXTENDS Integers, Sequences
CONSTANT NULL
VARIABLE s
Init == s = [i \in {1} |-> 0]
Next == s' = [i \in {1, 2} |-> 0]
Inv == [s EXCEPT ![NULL] = 42] = s
====
