---- MODULE MultiLevelInst ----
EXTENDS Integers
VARIABLE x

Mid == INSTANCE MidLayer WITH step <- 2, m <- x

LOCAL Offset(n) == n + 100

Init == x = 0
Next == x < 6 /\ Mid!Step
InvOk == x % 2 = 0 /\ Mid!Val = Offset(2 * x)
InvBad == Mid!Val = 2 * x
====
