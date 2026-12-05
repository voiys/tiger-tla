---- MODULE SeqOfConstSet ----
\* every element is the same constant set, which packs into a few bits
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = <<>>
Next == q' = IF Len(q) < 5 THEN Append(q, 1..32) ELSE q
Inv == Len(q) <= 5
====
