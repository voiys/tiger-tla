---- MODULE LetInstances ----
\* LET I == INSTANCE N in two definitions, each its own: as TLC, A's M
\* is not B's. An instance with parameters, applied and as an operator
\* argument, and a definition of the LET that uses it. LetOther's M, of
\* another file, is not this module's either.
EXTENDS Naturals, LetOther
Apply(Op(_), v) == Op(v)
A == LET M == INSTANCE LetH WITH c <- 1 IN M!Add(0)
B == LET M == INSTANCE LetH WITH c <- 2 IN M!Add(0)
C == LET Z(k) == INSTANCE LetH WITH c <- 10 * k IN <<Z(1)!Add(0), Z(2)!Add(5)>>
D == LET M == INSTANCE LetH WITH c <- 3
         G(v) == M!Add(v) + 1
     IN <<Apply(M!Add, 4), G(0)>>
ASSUME A = 1
ASSUME B = 2
ASSUME C = <<10, 25>>
ASSUME D = <<7, 4>>
ASSUME O = 5
====
