---------------------------- MODULE AssumeBase ----------------------------
\* TLC evaluates the set a filter ranges over even when the subset tested is
\* empty, so this ASSUME fails
EXTENDS Naturals

ASSUME {} \subseteq {n \in (1 \div 0) : TRUE}
==========================================================================
