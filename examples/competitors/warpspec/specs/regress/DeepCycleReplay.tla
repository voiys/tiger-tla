---- MODULE DeepCycleReplay ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
FairStep == x = 0 /\ x' \in 1..2
Seed == x = 0 /\ x' = 3
FinishShort == x = 1 /\ x' = 0
EnterAlias == x = 2 /\ x' = 5
Advance == x = 3 /\ x' = 4
FinishLong == x = 4 /\ x' = 0
AdvanceAlias == x = 5 /\ x' = 6
Trap == x = 6 /\ UNCHANGED x
Next == FairStep \/ Seed \/ FinishShort \/ EnterAlias \/ Advance \/ FinishLong \/ AdvanceAlias \/ Trap
Spec == Init /\ [][Next]_x /\ WF_x(FairStep)
V == CASE x = 5 -> 3 [] x = 6 -> 4 [] OTHER -> x
TypeOK == x \in 0..6
P == <>(x = 9)
====
