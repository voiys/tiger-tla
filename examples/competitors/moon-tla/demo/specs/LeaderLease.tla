---- MODULE LeaderLease ----
EXTENDS Integers
CONSTANTS Nodes, MaxTerm
VARIABLES term, leader, lease

vars == <<term, leader, lease>>

Init ==
    /\ term = 0
    /\ leader = "none"
    /\ lease = 0

Acquire(n) ==
    /\ lease = 0
    /\ term < MaxTerm
    /\ term' = term + 1
    /\ leader' = n
    /\ lease' = 2

Renew ==
    /\ leader # "none"
    /\ lease = 1
    /\ lease' = 2
    /\ UNCHANGED <<term, leader>>

Tick ==
    /\ lease > 0
    /\ lease' = lease - 1
    /\ leader' = IF lease = 1 THEN "none" ELSE leader
    /\ UNCHANGED term

Idle ==
    /\ lease = 0
    /\ term = MaxTerm
    /\ UNCHANGED vars

Next == (\E n \in Nodes : Acquire(n)) \/ Renew \/ Tick \/ Idle

LeaseSafety == (lease > 0) => (leader \in Nodes /\ term >= 1)
====
