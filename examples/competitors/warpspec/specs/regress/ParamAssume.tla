---- MODULE ParamAssume ----
\* A model with no behavior: TLC checks the ASSUME, which reads a lemma of a
\* parameterized instance, and finds no state
CONSTANTS Nodes, Strict

G(Succ) == INSTANCE ParamGraph

ASSUME \A Succ \in [Nodes -> SUBSET Nodes] : G(Succ)!Grows
====
