---- MODULE SeqCapEnabled ----
\* Inv asks ENABLED of an action that appends to a sequence already at the cap Bound gives it,
\* which the packed word cannot hold: TLC reports Inv violated in the initial state, and the
\* checker must stop rather than pass on the cut-short value. It stays out of manifest.json,
\* as its result differs from TLC's in kind
EXTENDS Integers, Sequences
VARIABLES s, x

Init == s = <<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>> /\ x = 0
Next == UNCHANGED s /\ x' = 1 - x

Bound == Len(s) <= 12
TypeOK == s \in Seq(Int) /\ x \in 0..1
Inv == ENABLED (Len(Append(s, 1)) <= 12 /\ x' = 1)
====
