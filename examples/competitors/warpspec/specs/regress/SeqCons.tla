---- MODULE SeqCons ----
\* Functions over 1..n with n a runtime length are packed sequences: removing an element,
\* an element type narrower or wider than the variable's, an empty or negative length, a
\* read past the length that only padding slots would make, and equality with a sequence
\* of another element type
EXTENDS Naturals, Sequences
VARIABLES q, r, s, ok
TypeOK == /\ q \in Seq(0..3) /\ Len(q) <= 3
          /\ r \in Seq(0..9) /\ Len(r) <= 3
          /\ s \in Seq({0, 1} \X {"a", "b"}) /\ Len(s) <= 2
          /\ ok \in BOOLEAN
Init == q = <<>> /\ r = <<>> /\ s = <<>> /\ ok = FALSE
Push(x) == /\ Len(q) < 3
           /\ q' = Append(q, x)
           /\ UNCHANGED <<r, s, ok>>
Drop == \E i \in 1..Len(q) :
          /\ q' = [j \in 1..(Len(q) - 1) |-> IF j < i THEN q[j] ELSE q[j + 1]]
          /\ UNCHANGED <<r, s, ok>>
Double == /\ r' = [j \in 1..Len(q) |-> 2 * q[j]]
          /\ UNCHANGED <<q, s, ok>>
Shift == /\ r' = [j \in 1..(Len(r) - 1) |-> r[j + 1]]
         /\ UNCHANGED <<q, s, ok>>
Pair == /\ s' = [j \in 1..(Len(q) - 1) |-> <<q[j] % 2, IF q[j + 1] > 1 THEN "a" ELSE "b">>]
        /\ UNCHANGED <<q, r, ok>>
Clamp == /\ ok' = ([j \in 1..Len(q) |-> IF q[j] > 1 THEN q[j] - 1 ELSE 0] = q)
         /\ UNCHANGED <<q, r, s>>
Next == (\E x \in 0..3 : Push(x)) \/ Drop \/ Double \/ Shift \/ Pair \/ Clamp
Inv == \A j \in 1..Len(s) : s[j][1] \in {0, 1}
====
