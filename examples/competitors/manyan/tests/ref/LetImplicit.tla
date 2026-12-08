---- MODULE LetImplicit ----
\* LET M == INSTANCE N, N's constant k substituted by the k in scope there,
\* by name: a LET's definition, a quantifier's variable, a parameter.
EXTENDS Naturals
A == LET k == 10
         M == INSTANCE ImpN
     IN M!Inc(1)
B == \A k \in {1, 2} : LET M == INSTANCE ImpN IN M!K = k
C(k) == LET M == INSTANCE ImpN IN M!K
ASSUME A = 11
ASSUME B
ASSUME C(4) = 4
====
