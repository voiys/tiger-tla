---- MODULE InternLazyDomain ----
\* membership in a function set whose domain is a SUBSET, tested without listing it
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1
        /\ q' = Append(q, [s \in SUBSET {1} |-> <<0>>])
TypeOK == q \in Seq([SUBSET {1} -> Seq(Nat)])
Bad == \A i \in DOMAIN q : q[i] \in [SUBSET {1} -> Seq(Nat)]
====
