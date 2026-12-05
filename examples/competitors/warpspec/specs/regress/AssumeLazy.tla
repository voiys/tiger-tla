---------------------------- MODULE AssumeLazy ----------------------------
\* TLC keeps a filter over SUBSET unbuilt, so its predicate is never evaluated
\* when the subset tested is empty
EXTENDS Integers

ASSUME {} \subseteq {x \in SUBSET {1} : 1 \div 0 = 1}
==========================================================================
