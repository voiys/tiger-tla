---- MODULE StringPsetTrace ----
\* TLC walks SUBSET s by size, then member by member in its order of the strings, by when it
\* interned each: the first pair is {"sf", "se"}, though "sa" and "sb" come first by text
EXTENDS Naturals, FiniteSets
VARIABLES s, x, phase
Names == {"sf", "se", "sd", "sc", "sb", "sa"}
Init == s = Names /\ x = {} /\ phase = 0
Next == \/ phase = 0 /\ s' = s \ {"sd"} /\ phase' = 1 /\ UNCHANGED x
        \/ /\ phase = 1
           /\ phase' = 2
           /\ UNCHANGED s
           /\ \E a \in SUBSET s : x' = a
TypeOK == s \subseteq Names /\ x \subseteq Names /\ phase \in 0..2
Inv == Cardinality(x) # 2
====
