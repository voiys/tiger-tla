---- MODULE IdentityInst ----
\* An operator constant substituted by the instantiating module's operator of the
\* same name, which the instance then applies, and a SPECIFICATION that reaches
\* [][Next]_v only through two definitions
EXTENDS Naturals, FiniteSets
VARIABLE s
Pick(x) == x + 1
INSTANCE OpConst WITH Pick <- Pick

Init == s = {1}
Next == Cardinality(s) < 3 /\ s' = Picked(s) \cup {1}
Spec == Init /\ [][Next]_s
Live == WF_s(Next)
LiveSpec == Spec /\ Live
MCSpec == LiveSpec

Inv == s \subseteq 1..3
====
