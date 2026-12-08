---- MODULE LetInstance ----
\* An instance with parameters a LET defines, applied.
EXTENDS Naturals
VARIABLE x
F == LET Z(b) == INSTANCE LetPair WITH y <- b + 10 IN Z(1)!Leib(2)
Init == x = F
Next == x' = x
Inv == x = {2, 11}
====
