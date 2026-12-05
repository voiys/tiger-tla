---- MODULE ParamCounter ----
\* A counter that also adds to a total, which ParamStateInst instantiates once per counter
EXTENDS Naturals
CONSTANT Max
VARIABLES ctr, total
Init == ctr = 0 /\ total = 0
Inc == ctr < Max /\ total < 5 /\ ctr' = ctr + 1 /\ total' = total + 1
Grew == ctr' > ctr
Reset == ctr = Max /\ ctr' = 0 /\ UNCHANGED total
Keep == UNCHANGED ctr
Stay == UNCHANGED <<ctr, total>>
Full == ctr = Max
TypeOK == ctr \in 0..Max
====
