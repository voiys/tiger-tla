---- MODULE SeqSelect ----
\* IF between sequences of different element types: a function over 1..n and a literal,
\* a function over 1..n and a variable, and a function whose elements are all one constant
EXTENDS Naturals, Sequences
VARIABLES q, r
TypeOK == /\ q \in Seq(0..3) /\ Len(q) <= 3
          /\ r \in Seq(0..9) /\ Len(r) <= 3
Init == q = <<>> /\ r = <<>>
Push(x) == Len(q) < 3 /\ q' = Append(q, x) /\ UNCHANGED r
Pick == r' = (IF Len(q) > 1 THEN [j \in 1..(Len(q) - 1) |-> q[j] + 5] ELSE Append(<<>>, 1)) /\ UNCHANGED q
Pick2 == r' = (IF Len(q) = 2 THEN [j \in 1..Len(q) |-> q[j] + 6] ELSE r) /\ UNCHANGED q
Zero == r' = [j \in 1..Len(q) |-> 0] /\ UNCHANGED q
Next == (\E x \in 0..3 : Push(x)) \/ Pick \/ Pick2 \/ Zero
====
