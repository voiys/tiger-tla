---- MODULE SelectSeqTuple ----
EXTENDS Sequences
CONSTANTS A, B
VARIABLE q
Init == q = <<<<A, B>>, <<B, A>>, <<A, A>>>>
Next == q' = SelectSeq(q, LAMBDA t : t[1] = A)
====
