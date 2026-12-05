---- MODULE SeqMember ----
\* A packed sequence compared with a function on another domain, tested for membership in
\* a function set and in products, and an IF between sequences whose caps differ, one of
\* them a CONSTRAINT's
EXTENDS Naturals, Sequences
VARIABLES n, q, b
TypeOK == /\ n \in 0..3 /\ q \in Seq(0..2) /\ b \in BOOLEAN
Limit == Len(q) <= 1
Init == n = 0 /\ q = <<>> /\ b = FALSE
Grow == n < 3 /\ n' = n + 1 /\ UNCHANGED <<q, b>>
Shrink == n > 0 /\ n' = n - 1 /\ UNCHANGED <<q, b>>
Put(x) == q' = <<x>> /\ UNCHANGED <<n, b>>
Flip == b' = (Len(IF b THEN q ELSE [j \in 1..n |-> 0]) = 2) /\ UNCHANGED <<n, q>>
Next == Grow \/ Shrink \/ (\E x \in 0..2 : Put(x)) \/ Flip
S == [j \in 1..n |-> j - 1]
Inv == /\ (S = [j \in {2} |-> 1]) = FALSE
       /\ (S = <<0, 1>>) = (n = 2)
       /\ (S \in [1..2 -> 0..1]) = (n = 2)
       /\ (S \in [{2} -> 0..1]) = FALSE
       /\ (S \in (0..0) \X (1..1)) = (n = 2)
       /\ (S \in (0..0) \X (1..1) \X (0..2)) = (n = 3)
       /\ (q \in [1..1 -> {1, 2}]) = (q # <<>> /\ q[1] > 0)
====
