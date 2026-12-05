---- MODULE SeqTailWord ----
\* Tail of a one-element sequence whose element fills the rest of its word
EXTENDS Naturals, Sequences
VARIABLES a, t
TypeOK == /\ a \in SUBSET (1..63)
          /\ t \in Seq(SUBSET (1..63)) /\ Len(t) <= 1
Init == a = {} /\ t = <<{1}>>
Next == \/ \E x \in {1, 63} : a' = a \cup {x} /\ t' = <<a'>>
        \/ a' = {} /\ t' = Tail(t) \o <<a>>
Inv == /\ Len(Tail(<<a>>)) = 0
       /\ Len(t) = 1
====
