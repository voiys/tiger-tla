---- MODULE ViewBranch ----
\* Two incomparable sink accepting components under an identity VIEW: TLC reports
\* 0 -> 2 stuttering under -fp 0, 21, 34 and 0 -> 1 stuttering under -fp 3, 4
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == (x = 0 /\ x' \in {1, 2}) \/ (x > 0 /\ x' = x)
Spec == Init /\ [][Next]_x
V == x
TypeOK == x \in 0..3
P == []<>(x = 3)
====
