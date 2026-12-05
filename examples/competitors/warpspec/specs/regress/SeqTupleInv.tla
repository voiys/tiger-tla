---- MODULE SeqTupleInv ----
\* test27's shape: a sequence of tuples from a product of model-value sets, checked by index
EXTENDS Naturals, Sequences
CONSTANT Data, Addr, d1, a1, a2
VARIABLE out
Init == out = <<>>
Next == Len(out) < 2 /\ \E o \in Data \X Addr : out' = out \o <<o>>
InvLen == \A i \in 1..Len(out) : out[i] \in Data \X Addr
InvFirst == Len(out) > 0 => out[1] \in Data \X Addr
InvDomain == \A i \in DOMAIN out : out[i] \in Data \X Addr
====
