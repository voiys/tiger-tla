---- MODULE RuntimeErrorPrint ----
\* Next prints, then fails an Assert from x = 1: naming the failing action prints nothing again
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x < 3 /\ PrintT(<<"n", x>>) /\ Assert(x # 1, "boom") /\ x' = x + 1
====
