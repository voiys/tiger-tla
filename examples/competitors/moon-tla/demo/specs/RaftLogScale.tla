---- MODULE RaftLogScale ----
EXTENDS Integers, FiniteSets
CONSTANTS Nodes, MaxTerm, MaxLog
VARIABLES term, role, logLen, commitIdx

vars == <<term, role, logLen, commitIdx>>

Quorum == {S \in SUBSET Nodes : Cardinality(S) >= 2}

Init ==
    /\ term = [n \in Nodes |-> 0]
    /\ role = [n \in Nodes |-> "follower"]
    /\ logLen = [n \in Nodes |-> 0]
    /\ commitIdx = 0

Elect(n) ==
    /\ role[n] = "follower"
    /\ term[n] < MaxTerm
    /\ \A m \in Nodes : ~(role[m] = "leader" /\ term[m] = term[n] + 1)
    /\ term' = [term EXCEPT ![n] = term[n] + 1]
    /\ role' = [role EXCEPT ![n] = "leader"]
    /\ UNCHANGED <<logLen, commitIdx>>

StepDown(n) ==
    /\ role[n] = "leader"
    /\ role' = [role EXCEPT ![n] = "follower"]
    /\ UNCHANGED <<term, logLen, commitIdx>>

AppendLeader(n) ==
    /\ role[n] = "leader"
    /\ logLen[n] < MaxLog
    /\ logLen' = [logLen EXCEPT ![n] = logLen[n] + 1]
    /\ UNCHANGED <<term, role, commitIdx>>

Replicate(src, dst) ==
    /\ role[src] = "leader"
    /\ src # dst
    /\ term[dst] <= term[src]
    /\ logLen[dst] < logLen[src]
    /\ term' = [term EXCEPT ![dst] = term[src]]
    /\ role' = [role EXCEPT ![dst] = "follower"]
    /\ logLen' = [logLen EXCEPT ![dst] = logLen[dst] + 1]
    /\ UNCHANGED commitIdx

AdvanceCommit(n) ==
    /\ role[n] = "leader"
    /\ commitIdx < logLen[n]
    /\ \E q \in Quorum : \A m \in q : logLen[m] >= commitIdx + 1
    /\ commitIdx' = commitIdx + 1
    /\ UNCHANGED <<term, role, logLen>>

Next ==
    \/ \E n \in Nodes : Elect(n) \/ StepDown(n) \/ AppendLeader(n) \/ AdvanceCommit(n)
    \/ \E s, d \in Nodes : Replicate(s, d)

CommitSafety ==
    commitIdx <= MaxLog /\ (\E q \in Quorum : \A m \in q : logLen[m] >= commitIdx)
ElectionSafety ==
    \A a, b \in Nodes : (role[a] = "leader" /\ role[b] = "leader" /\ term[a] = term[b]) => a = b
====
