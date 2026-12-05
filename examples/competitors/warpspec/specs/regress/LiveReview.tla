---- MODULE LiveReview ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
InitMany == x \in 0..2
Stay == UNCHANGED x
Step == x' = 1
TwoSteps == x' = 1 \/ x' = 2
Next == Step \/ Stay
NoZero == x # 0
OnlyZero == x = 0
OnlyStart == x = 0 \/ x = 2
NoStep == [][FALSE]_x
AllowEdge == x' = 0
Reached == <>(x = 1)
AlwaysZero == [](x = 0)
EmptyAll == \A i \in {} : <>(x = i)
FailIfSame == x' = x /\ Assert(FALSE, "boom")
OtherStep == <><<FailIfSame>>_x
BoxCheck == [][FailIfSame]_x
BadLater == x = 0 \/ Assert(FALSE, "boom")
InitCheck == BadLater
Mix == NoStep /\ <>BadLater
xNotOne == x # 1
Toggle == x' = 1 - x
Alternative == Toggle \/ Assert(FALSE, "boom")
FairAlt == Init /\ [][Toggle]_x /\ WF_x(Alternative)
FairPlain == Init /\ [][Toggle]_x /\ WF_x(Toggle)
BareAngle == <><<Toggle>>_x
RepeatedAngle == []<><<FailIfSame>>_x
BoxSynthetic == [][IF x' # x \/ x = 1 THEN TRUE ELSE Assert(FALSE, "boom")]_x
EnabledAngle == <>(ENABLED <<Toggle>>_x)
AngleVar == []<><<Toggle>>_x
Frame == [][UNCHANGED x]_x
TemporalIf == IF x = 0 THEN <>(x = 1) ELSE <>(x = 2)
MixNamed == NoStep /\ Reached
====
