---- MODULE PrunedChecksOrder ----
\* The step 0 -> 1 fails the first Assert of Fits, and TLC stops at that error; the second
\* Assert holds there and must not hide it, on a step ACTION_CONSTRAINT prunes
\* (PrunedChecksOrder.cfg) and on one it keeps (ActionCheckOrder.cfg)
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x' \in 0..2
Keep == x' = 0
Fits == Assert(x' = 0, "first") /\ Assert(x = 0, "second")
Prop == [][Fits]_x
====
