---- MODULE TraceWideSeq ----
\* A sequence of twenty 10-bit elements, 205 bits held in four words, through every
\* sequence operator: Append at its cap (issue #26), Head, Tail, EXCEPT, SubSeq, \o,
\* SelectSeq, indexing and equality. Bad fails at depth 3, against TLC's trace in
\* results/tlc/regress/trace_wideseq-w1.log
EXTENDS Naturals, Sequences
VARIABLES s, k
N == 20
TypeOK == /\ s \in Seq(0..1023)
          /\ Len(s) <= N
          /\ k \in 0..5
Init == s = [i \in 1..N |-> i * 50] /\ k = 0
Rot == s' = Tail(Append(s, Head(s)))
Bump == Len(s) >= 3 /\ s' = [s EXCEPT ![3] = (s[3] + 7) % 1024]
Cut == Len(s) > 2 /\ s' = SubSeq(s, 2, Len(s) - 1)
Cat == Len(s) <= N - 2 /\ s' = s \o <<k, k + 1>>
Keep == s' = SelectSeq(s, LAMBDA x : x % 100 /= 0)
Grow == Len(s) < N /\ s' = Append(s, Len(s))
Next == k < 5 /\ k' = k + 1 /\ (Rot \/ Bump \/ Cut \/ Cat \/ Keep \/ Grow)
Same == k = 0 => s = [i \in 1..N |-> i * 50]
Small == Len(s) = 0 \/ s[Len(s)] < 1024
Bad == ~(k = 3 /\ Len(s) = 16)
====
