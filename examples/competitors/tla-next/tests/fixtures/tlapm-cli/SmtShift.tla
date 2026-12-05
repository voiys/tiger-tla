---- MODULE SmtShift ----
EXTENDS TLAPS, Integers
CONSTANTS P(_), Q(_), S
F(X(_)) == X(1)
G(X(_)) == X(2)
THEOREM TRUE \/ [i,j \in S |-> F(P)] = [i,j \in S |-> F(P)] BY Z3
====
