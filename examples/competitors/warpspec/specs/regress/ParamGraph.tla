---- MODULE ParamGraph ----
\* A constant module that ParamAssume instantiates with a parameter; Grows has a proof,
\* whose steps must not run into its statement
CONSTANTS Nodes, Succ, Strict

Out(S) == UNION {Succ[n] : n \in S}

LEMMA Grows == \A S \in SUBSET Nodes : Out(S) \subseteq Nodes /\ (Strict => S \subseteq Out(S))
  <1>1. TRUE
    OBVIOUS
  <1>2. QED
    BY <1>1 DEF Out
====
