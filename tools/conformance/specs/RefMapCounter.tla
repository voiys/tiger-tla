---- MODULE RefMapCounter ----
EXTENDS Integers
VARIABLES hi, lo

absC == IF lo = 2 THEN hi + 1 ELSE hi
Abs == INSTANCE AbsCounter WITH c <- absC

Init == hi = 0 /\ lo = 0

TickOk ==
    \/ (hi < 3 /\ lo = 0 /\ lo' = 1 /\ UNCHANGED hi)
    \/ (hi < 3 /\ lo = 1 /\ hi' = hi + 1 /\ lo' = 0)
    \/ (hi = 3 /\ UNCHANGED <<hi, lo>>)

TickSkipBad ==
    \/ (hi < 2 /\ hi' = hi + 2 /\ UNCHANGED lo)
    \/ (hi >= 2 /\ UNCHANGED <<hi, lo>>)

SpecOk == Init /\ [][TickOk]_<<hi, lo>>
SpecBad == Init /\ [][TickSkipBad]_<<hi, lo>>
RefSpec == Abs!Spec
====
