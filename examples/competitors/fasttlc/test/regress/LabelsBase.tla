---- MODULE LabelsBase ----
EXTENDS Naturals
CONSTANT c

Sum(S) == {e + c : e \in S}
Lim(n) == \A k \in 1..n : below(k):: LET m ++ d == m + d + c IN k ++ n > c
THEOREM Thm == fact:: c = c
====
