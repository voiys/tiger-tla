---- MODULE InvBoundSeen ----
\* A successor past an invariant bound whose value also flows into an inferred universe in
\* the same step: seen' = {3} must be encoded too, so the violation reports as one
EXTENDS Naturals, Sequences
VARIABLES s, seen
Init == s = <<0>> /\ seen = {}
Next == s' = Append(s, 3) /\ seen' = {s'[2]}
TypeOK == s \in Seq(0..2)
Limit == Len(s) <= 2
====
