---------------------------- MODULE Graphed ----------------------------
\* The graph operators TLC implements in Java (CommunityModules), whose
\* definitions cannot be evaluated (`\E p \in Path(G)` over Seq).
EXTENDS Naturals, Sequences, FiniteSets

D == INSTANCE Graphs
U == INSTANCE UndirectedGraphs

VARIABLE n

G == [node |-> {1, 2, 3, 4}, edge |-> {<<1, 2>>, <<2, 3>>, <<3, 1>>}]
H == [node |-> {1, 2, 3, 4}, edge |-> {{1, 2}, {3, 3}}]

Init == n \in {1, 2, 3, 4}
Next == UNCHANGED n
Spec == Init /\ [][Next]_n

Reach  == D!AreConnectedIn(n, 1, G) <=> n # 4
Paths  == Cardinality(D!SimplePath(G)) = 10
Parts  == U!ConnectedComponents(H) = {{1, 2}, {3}, {4}}
======================================================================
