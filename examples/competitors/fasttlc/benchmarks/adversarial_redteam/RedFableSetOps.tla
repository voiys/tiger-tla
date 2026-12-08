---- MODULE RedFableSetOps ----
EXTENDS Integers, FiniteSets
VARIABLES S, P
Pairs(T) == {<<a, b>> \in T \X T : a < b}
Init == S = {} /\ P = {}
Add == \E T \in SUBSET (1..3) : S \subseteq T /\ Cardinality(T) = Cardinality(S) + 1 /\ S' = T /\ P' = Pairs(T)
Del == \E <<a, b>> \in P : S' = S \ {a} /\ P' = {<<c, d>> \in P : c # a /\ d # a}
Next == Add \/ Del
InvCard == 2 * Cardinality(P) = Cardinality(S) * (Cardinality(S) - 1)
InvUnion == UNION {{a, b} : <<a, b>> \in P} = (IF Cardinality(S) >= 2 THEN S ELSE {})
InvSub == {T \in SUBSET S : Cardinality(T) = 2} = {{a, b} : <<a, b>> \in P}
InvPairs == P = Pairs(S)
====
