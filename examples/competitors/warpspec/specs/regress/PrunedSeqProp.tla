---- MODULE PrunedSeqProp ----
\* Fits reads Append(s, 1) on a sequence already at the cap Bound gives it, which the packed
\* word cannot hold: TLC reports Prop violated on the step CONSTRAINT prunes, and the
\* checker must stop with an encoding overflow rather than pass on the cut-short value.
\* It stays out of manifest.json, as its result differs from TLC's in kind
EXTENDS Integers, Sequences
VARIABLES s, x

Init == s = <<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>> /\ x = 0
Next == UNCHANGED s /\ x' = 1

Bound == Len(s) <= 12 /\ x <= 0
TypeOK == s \in Seq(Int)
Fits == Len(Append(s, 1)) <= 12
Prop == [][Fits]_x
====
