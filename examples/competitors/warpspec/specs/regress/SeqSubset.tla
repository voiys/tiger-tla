---- MODULE SeqSubset ----
\* Sets of sequences typed by SUBSET Seq(S) and their members' length bounds in an
\* invariant, written either way round: ranging over a set of sequences, extending its
\* members and membership of the set in SUBSET Seq(S)
EXTENDS Naturals, Sequences
VARIABLES todo, done
TypeOK == /\ todo \in SUBSET Seq(1..3)
          /\ \A s \in todo : Len(s) < 3
          /\ done \in SUBSET Seq(1..3)
          /\ \A s \in done : 2 = Len(s)
Init == todo = {<<>>} /\ done = {}
Grow == \E s \in todo :
          LET exts == {Append(s, c) : c \in {c \in 1..3 : s = <<>> \/ c # s[Len(s)]}}
          IN IF Len(s) = 1
             THEN todo' = todo \ {s} /\ done' = done \cup exts
             ELSE todo' = (todo \ {s}) \cup exts /\ UNCHANGED done
Reset == \E s \in done : todo' = todo \cup {SubSeq(s, 1, 1)} /\ done' = done \ {s}
Next == Grow \/ Reset
Inv == \A s \in done : s[1] # s[2]
====
