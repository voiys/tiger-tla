------------------------------- MODULE WideSeq -------------------------------
\* A queue with no length bound whose 10-bit elements leave one word room for only 6, so it
\* is held in two words, with room for 12; it reaches 9 elements. Append, RemoveAt (SubSeq
\* and \o), SelectSeq, EXCEPT, indexing, Len, Head, Tail, Range and equality all act on it
\* past its first word
EXTENDS Naturals, Sequences, SequencesExt

VARIABLES q, n

Init == q = <<>> /\ n = 0

Put == /\ n < 9
       /\ q' = Append(q, [a |-> n, b |-> 9 - n])
       /\ n' = n + 1

Drop(i) == /\ q' = RemoveAt(q, i)
           /\ UNCHANGED n

Mark(i) == /\ q[i].b > 0
           /\ q' = [q EXCEPT ![i].b = 0]
           /\ UNCHANGED n

Sweep == /\ Len(q) > 7
         /\ q' = SelectSeq(q, LAMBDA e : e.b > 0)
         /\ UNCHANGED n

Next == Put \/ Sweep \/ \E i \in 1..Len(q) : Drop(i) \/ Mark(i)

Inv == /\ Len(q) <= n
       /\ \A i \in 1..Len(q) : q[i].a < n /\ q[i].b \in {0, 9 - q[i].a}
       /\ \A i \in 1..Len(q) - 1 : q[i].a < q[i + 1].a
       /\ q /= <<>> => Head(q) = q[1] /\ Tail(q) = SubSeq(q, 2, Len(q))
       /\ {e.a : e \in Range(q)} \subseteq 0..n - 1
       /\ SelectSeq(q, LAMBDA e : TRUE) = q
=============================================================================
