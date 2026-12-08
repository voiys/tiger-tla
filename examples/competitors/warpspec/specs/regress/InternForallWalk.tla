---- MODULE InternForallWalk ----
\* An action-level \A over an interned domain, before every variable is assigned, walks
\* member 1, then the rest last first (3, 2), so TLCSet(1, i) leaves 2 in register 1
EXTENDS Naturals, Sequences, TLC
VARIABLES q, x
Init == q = << >> /\ x = 0 /\ TLCSet(1, 0)
Grow == x = 0 /\ Len(q) < 3 /\ q' = Append(q, <<0>>) /\ UNCHANGED x
Step == /\ x = 0
        /\ Len(q) = 3
        /\ (\A i \in DOMAIN q : TLCSet(1, i + 0))
        /\ x' = 1
        /\ UNCHANGED q
Hold == x = 1 /\ UNCHANGED <<q, x>>
Next == Grow \/ Step \/ Hold
TypeOK == q \in Seq(Seq(Nat))
Inv == x = 0 \/ TLCGet(1) = 3
====
