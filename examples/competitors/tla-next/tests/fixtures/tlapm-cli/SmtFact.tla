---- MODULE SmtFact ----
EXTENDS TLAPS
CONSTANTS S, Op(_)
ASSUME A == Op(S) = S
THEOREM [x, y \in S |-> Op(S)] = S BY A, SMT
CONSTANT T
ASSUME Name == T = T
THEOREM [x, y \in T |-> T] = T \/ TRUE BY Name, SMT
====
