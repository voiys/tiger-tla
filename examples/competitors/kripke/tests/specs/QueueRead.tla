------------------------------ MODULE QueueRead ------------------------------
\* TLCGet("queue") in a temporal property, as trace validation reads it
\* (etcd-io/raft's Traceetcdraft): TLC evaluates a state's predicates once
\* its successors are on the queue, so a behavior of one successor a state
\* has 1 there until its end. With a second successor (Branch), 2.
EXTENDS Naturals, TLC

VARIABLE l

Init == l = 1
Next == l < 4 /\ l' = l + 1
Branch == Next \/ (l = 2 /\ l' = 9)

Spec == Init /\ [][Next]_l
BranchSpec == Init /\ [][Branch]_l

Matched == [](l <= 3 => [](TLCGet("queue") = 1 \/ l > 3))
=============================================================================
