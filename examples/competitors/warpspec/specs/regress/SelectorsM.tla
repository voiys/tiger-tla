---- MODULE SelectorsM ----
\* The module Selectors instantiates and selects from through the instance, under its
\* substitutions
EXTENDS Integers
CONSTANT K
VARIABLE y
P(a) == /\ a > 0
        /\ lab :: y + a > K
        /\ \E j \in 1..3 : inner(j) :: j * y = a
L == LET t == y * 2
         G(b) == b + t
     IN  t + G(1)
====
