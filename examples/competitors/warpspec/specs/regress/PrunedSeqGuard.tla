---- MODULE PrunedSeqGuard ----
\* An ENABLED on a step CONSTRAINT prunes appends past the sequence capacity Bound gives s, and
\* its guard reads the appended value: TLC finds the ENABLED true (Len = 13, element 13 is 1),
\* so each Prop fails on that step. The checker cannot hold the 13th element, so it must stop
\* rather than pass, whether the guard folds to false (Fold), sits in a disjunction (Fork) or
\* reads the lost element (Elem)
EXTENDS Integers, Sequences
VARIABLES s, x, y
Init == s = <<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>> /\ x = 0 /\ y = 13
Next == UNCHANGED <<s, y>> /\ x' = 1
Bound == Len(s) <= 12 /\ x <= 0
TypeOK == s \in Seq(Int) /\ y \in 1..13
Fold == ~(ENABLED (Len(Append(s, 1)) > 12 /\ x' = 1))
Fork == ~(ENABLED (((Len(Append(s, 1)) > 12) \/ FALSE) /\ x' = 1))
Elem == ~(ENABLED (Append(s, 1)[y] = 1 /\ x' = 1))
PropFold == [][Fold]_x
PropFork == [][Fork]_x
PropElem == [][Elem]_x
====
