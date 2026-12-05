---- MODULE ChooseOrderVar ----
\* CHOOSE over sets held in state variables, and over SUBSET of one, takes the least element
\* in TLC's order, where sets, tuples and records are ordered by size first: each step moves
\* the least remaining element out, so every element left is at least as large
EXTENDS Naturals, FiniteSets, Sequences
VARIABLES S, T, X, p, q, r
TypeOK == /\ S \subseteq SUBSET {1, 2}
          /\ T \subseteq {<<0, 0>>, <<1>>, <<2>>}
          /\ X \subseteq {1, 2, 3}
          /\ p \in SUBSET {1, 2}
          /\ q \in {<<>>, <<0, 0>>, <<1>>, <<2>>}
          /\ r \in SUBSET {1, 2, 3}
Init == /\ S \in {{{1, 2}, {2}}, {{1, 2}, {1}, {}}, SUBSET {1, 2}}
        /\ T \in {{<<0, 0>>, <<1>>}, {<<0, 0>>, <<2>>, <<1>>}}
        /\ X \in {{1, 2, 3}, {1, 2}}
        /\ p = {}
        /\ q = <<>>
        /\ r = {}
Next == \/ /\ S # {}
           /\ p' = CHOOSE E \in S : TRUE
           /\ S' = S \ {p'}
           /\ UNCHANGED <<T, X, q, r>>
        \/ /\ T # {}
           /\ q' = CHOOSE t \in T : TRUE
           /\ T' = T \ {q'}
           /\ UNCHANGED <<S, X, p, r>>
        \/ /\ r = {}
           /\ r' = CHOOSE E \in SUBSET X : E = {1, 2} \/ E = {3} \/ E = X
           /\ UNCHANGED <<S, T, X, p, q>>
        \/ /\ S = {} /\ T = {} /\ r # {}
           /\ UNCHANGED <<S, T, X, p, q, r>>
Inv == /\ \A E \in S : Cardinality(E) >= Cardinality(p)
       /\ \A t \in T : Len(t) >= Len(q)
       /\ r # {} => r = IF X = {1, 2, 3} THEN {3} ELSE {1, 2}
====
