------------------------------ MODULE ErrorAfter ------------------------------
\* An error in a state's expansion after successors: TLC checks and queues
\* each successor as it finds it, so those of Up are counted, and one that
\* violates an invariant is reported rather than Bad's error.
EXTENDS Integers
VARIABLE x
Init == x = 0
Up == x' = x + 1
Bad == x = 1 /\ x' = 1 \div (x - 1)
Next == Up \/ Bad
\* One action, not split (a conjunction): its successors before the error
\* are counted too.
Within == TRUE /\ \E v \in {1, 2, 3} : x' = v /\ (v < 3 \/ x \div 0 = 1)
Inv == x < 2
Wide == x < 5
=============================================================================
