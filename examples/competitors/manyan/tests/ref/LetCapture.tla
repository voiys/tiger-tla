---- MODULE LetCapture ----
\* LET I == INSTANCE N WITH c <- e, where e uses names bound around the
\* LET: a parameter, a definition of the LET, a quantifier's variable, a
\* LAMBDA's parameter; I!D alone, and as an operator argument.
EXTENDS Naturals
Apply(Op(_), v) == Op(v)
F(p) == LET M == INSTANCE LetH WITH c <- p IN M!Add(1)
G(p) == LET a == p * 2
            M == INSTANCE LetH WITH c <- a + 1
        IN <<M!C, Apply(M!Add, 10)>>
H == \A x \in {1, 2} : LET M == INSTANCE LetH WITH c <- x IN M!C = x
K == Apply(LAMBDA q : LET M == INSTANCE LetH WITH c <- q IN M!Add(0), 7)
ASSUME F(3) = 4
ASSUME G(2) = <<5, 15>>
ASSUME H
ASSUME K = 7
====
