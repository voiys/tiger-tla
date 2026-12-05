---- MODULE DyadicMsgs ----
\* Records Next appends to a sequence Init leaves empty type its elements as
\* records, and DyadicRationals, which no --lib names, reduces through TLC's
\* Java gcd (its own definition takes Max of an empty set for 0/2)
EXTENDS Naturals, Sequences, DyadicRationals
VARIABLES w, msgs

Init == w = One /\ msgs = <<>>

Send == /\ Len(msgs) < 3
        /\ w # Zero
        /\ w.den < 8
        /\ w' = Half(w)
        /\ msgs' = Append(msgs, Half(w))

Recv == /\ msgs # <<>>
        /\ w' = Add(w, Head(msgs))
        /\ msgs' = Tail(msgs)

Drop == /\ msgs # <<>>
        /\ w' = Zero
        /\ msgs' = <<>>

Reset == /\ w = Zero
         /\ msgs = <<>>
         /\ w' = One
         /\ UNCHANGED msgs

Next == Send \/ Recv \/ Drop \/ Reset

Inv == w.den <= 16 /\ \A i \in 1..Len(msgs) : IsDyadicRational(msgs[i])
====
