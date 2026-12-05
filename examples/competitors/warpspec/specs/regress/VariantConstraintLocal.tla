------------------------ MODULE VariantConstraintLocal ------------------------
\* Message has field done in the initial state and only q after, so reading done on the
\* successor is TLC's error before x <= 0 would prune it, though no variable holds records
\* of two shapes
EXTENDS Naturals, Sequences
VARIABLES s, x, useLiteral
TypeOK == s \in Seq([q : Nat]) /\ Len(s) <= 1 /\ x \in 0..1
Init == s = <<[q |-> 0]>> /\ x = 0 /\ useLiteral = TRUE
Next == UNCHANGED s /\ x' = 1 /\ useLiteral' = FALSE
Message == Head(IF useLiteral THEN <<[done |-> TRUE]>> ELSE s)
Bound == Message.done /\ x <= 0
==============================================================================
