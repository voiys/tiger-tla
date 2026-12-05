---- MODULE SetToSeqStrings ----
\* SetToSeq of a set of strings a state holds lists them in TLC's order, when TLC first saw
\* each string (here as Order lists them), not by their text
EXTENDS Integers, Sequences, SequencesExt
VARIABLE s
Order == <<"zeta", "alpha", "mid">>
Rank(w) == CHOOSE i \in 1 .. 3 : Order[i] = w
Init == s = {}
Next == \E w \in {"mid", "alpha", "zeta"} : w \notin s /\ s' = s \cup {w}
Inv == LET q == SetToSeq(s) IN \A i \in 1 .. Len(q) - 1 : Rank(q[i]) < Rank(q[i + 1])
====
