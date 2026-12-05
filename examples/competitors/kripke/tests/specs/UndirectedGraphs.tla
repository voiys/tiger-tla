------------------------- MODULE UndirectedGraphs -------------------------
\* The definitions of CommunityModules' UndirectedGraphs that TLC
\* implements in Java, which kripke implements natively.
EXTENDS Naturals, Sequences

Path(G) == {p \in Seq(G.node) :
             /\ p # << >>
             /\ \A i \in 1..(Len(p)-1) : {p[i], p[i+1]} \in G.edge}

ConnectedComponents(G) ==
    LET IsCC(S) == /\ S # {}
                   /\ \A m,n \in S : \E p \in Seq(S) :
                         /\ p # << >>
                         /\ p[1] = m /\ p[Len(p)] = n
                         /\ \A i \in 1 .. Len(p)-1 : {p[i], p[i+1]} \in G.edge
    IN  { S \in SUBSET G.node :
            /\ IsCC(S)
            /\ \A T \in SUBSET G.node : S \subseteq T /\ S # T => ~ IsCC(T)
        }
======================================================================
