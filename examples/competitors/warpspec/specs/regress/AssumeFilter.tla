---------------------------- MODULE AssumeFilter ----------------------------
\* TLC builds a filter over a set it can list as it evaluates it, so the
\* predicate fails though the subset tested is empty
EXTENDS Integers

ASSUME {} \subseteq {n \in {1} : 1 \div (n - 1) = 1}
==========================================================================
