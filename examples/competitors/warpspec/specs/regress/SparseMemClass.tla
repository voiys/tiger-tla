---- MODULE SparseMemClass ----
\* A tuple tested against a nonempty sparse set of integers is TLC's evaluation error
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = {1}
TypeOK == s \subseteq 0..9999
Inv == <<1, 2>> \notin s
====
