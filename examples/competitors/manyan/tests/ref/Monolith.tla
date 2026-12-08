---- MODULE Monolith ----
\* Modules in one file: Ticker after this one, the text between them
\* not read. Fairness with an operator applied as its subscript.
EXTENDS Naturals
VARIABLE x
C == INSTANCE Ticker WITH c <- x
Id(v) == v
Spec == C!Init /\ [][C!Next]_x /\ WF_Id(x)(C!Next)
Done == <>(x = 3)
====
Text between modules is not read.
---- MODULE Ticker ----
EXTENDS Naturals
VARIABLE c
Init == c = 0
Next == c < 3 /\ c' = c + 1
====
