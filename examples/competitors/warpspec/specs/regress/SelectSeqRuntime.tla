---- MODULE SelectSeqRuntime ----
\* SelectSeq whose test depends on the state: over a tuple of runtime elements, which
\* keeps a number of them known only at run time, and over a sequence variable, with an
\* operator name, a LAMBDA and a LET-defined test
EXTENDS Naturals, Sequences
VARIABLES s, k, t
TypeOK == s \in Seq(0..3) /\ k \in 0..3
Bound == Len(s) <= 4
Init == s = <<1, 2, 3>> /\ k = 1 /\ t = <<>>
Above(e) == e > k
Next == /\ k' \in {(k + 1) % 4, (k + 3) % 4}
        /\ s' = IF Len(s) < 4 THEN Append(SelectSeq(s, Above), k)
                ELSE SelectSeq(s, LAMBDA e : e # k)
        /\ t' = LET Odd(e) == (e + k) % 2 = 1
                IN SelectSeq(<<k, (k + 1) % 4, 2>>, Odd)
Inv == /\ Len(SelectSeq(s, LAMBDA e : e >= k)) <= Len(s)
       /\ Len(t) <= 3
====
