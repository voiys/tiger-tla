---- MODULE RecAccumLoop ----
\* Recursion that accumulates with Append and \cup over runtime sets: each call
\* lowers to a loop carrying the accumulator, called from actions and invariants
EXTENDS Naturals, Sequences, FiniteSets
RECURSIVE OrderSet(_)
OrderSet(S) == IF S = {} THEN <<>> ELSE
    LET e == CHOOSE e \in S : TRUE
    IN  Append(OrderSet(S \ {e}), e)
RECURSIVE Reach(_, _)
Reach(g, vs) == IF vs = {} THEN {} ELSE
    LET next == {c \in 1..5 : \E v \in vs : <<v, c>> \in g} IN next \cup Reach(g, next \ vs)
VARIABLES s, g, log
Init == s = {} /\ g = {} /\ log = <<>>
Add(x) == x \notin s /\ s' = s \cup {x} /\ log' = OrderSet(s') /\ UNCHANGED g
Edge(a, b) == a < b /\ <<a, b>> \notin g /\ g' = g \cup {<<a, b>>} /\ UNCHANGED <<s, log>>
Next == \E x \in 1..5 : Add(x) \/ \E y \in 1..5 : Edge(x, y)
Inv == /\ Len(log) <= Cardinality(s)
       /\ \A i \in 1..Len(log) : log[i] \in s
       /\ Reach(g, {1}) \subseteq 2..5
Ord == \A i, j \in 1..Len(OrderSet(s)) : i < j => OrderSet(s)[i] > OrderSet(s)[j]
====
