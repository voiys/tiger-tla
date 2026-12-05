---- MODULE SymmetryView ----
EXTENDS Naturals, TLC
CONSTANT Nodes
VARIABLES active, clock

Perms == Permutations(Nodes)
View == active

Init ==
  /\ active = {}
  /\ clock = 0

Join(n) ==
  /\ n \notin active
  /\ active' = active \cup {n}
  /\ clock' = (clock + 1) % 4

Leave(n) ==
  /\ n \in active
  /\ active' = active \ {n}
  /\ clock' = (clock + 1) % 4

Next == \E n \in Nodes : Join(n) \/ Leave(n)

TypeOK == active \subseteq Nodes /\ clock \in 0..3
====
