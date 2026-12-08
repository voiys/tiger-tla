---- MODULE Deep3CycleReplay ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
FairStep == x = 0 /\ x' \in 1..2
Seed == x = 0 /\ x' = 3
FinishShort == x = 1 /\ x' = 0
EnterAlias == x = 2 /\ x' = 6
Advance1 == x = 3 /\ x' = 4
Advance2 == x = 4 /\ x' = 5
FinishLong == x = 5 /\ x' = 0
Alias1 == x = 6 /\ x' = 7
Alias2 == x = 7 /\ x' = 8
Trap == x = 8 /\ UNCHANGED x
Next == FairStep \/ Seed \/ FinishShort \/ EnterAlias \/ Advance1 \/ Advance2 \/ FinishLong \/ Alias1 \/ Alias2 \/ Trap
Spec == Init /\ [][Next]_x /\ WF_x(FairStep)
V == CASE x = 6 -> 3 [] x = 7 -> 4 [] x = 8 -> 5 [] OTHER -> x
TypeOK == x \in 0..8
P == <>(x = 9)
====
