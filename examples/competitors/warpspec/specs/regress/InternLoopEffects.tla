---- MODULE InternLoopEffects ----
\* TLCSet in a loop over an interned sequence's domain acts once per member
EXTENDS Naturals, Sequences, TLC
VARIABLE q
Init == /\ TLCSet(0, 0)
        /\ q = << >>
Next == /\ Len(q) < 3
        /\ (\A i \in DOMAIN q : TLCSet(0, TLCGet(0) + 1))
        /\ TLCGet(0) = (Len(q) * (Len(q) + 1)) \div 2
        /\ q' = Append(q, <<0>>)
TypeOK == q \in Seq(Seq(Nat))
====
