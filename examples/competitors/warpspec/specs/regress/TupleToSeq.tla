---- MODULE TupleToSeq ----
\* Init gives q one tuple of three, and no invariant types it; SelectSeq stores sequences of a
\* length known only at run time, so q is typed as a sequence rather than a fixed tuple
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = <<1, 2, 3>>
Remove(c) == SelectSeq(q, LAMBDA e : e # c)
Next == \E c \in {1, 2, 3} : /\ \E i \in 1..Len(q) : q[i] = c
                             /\ q' = Remove(c)
Short == Len(q) <= 3
====
