---- MODULE PrimedCurPeerMemo ----
EXTENDS Naturals, FiniteSets

CONSTANTS Nodes, MaxRound

VARIABLES msgs, acked, round

vars == <<msgs, acked, round>>

OkMsgs == { m \in msgs : m.r = round }
HasQuorum == Cardinality(OkMsgs) >= 2

Init ==
    /\ msgs = {}
    /\ acked = {}
    /\ round = 0

Send(n) ==
    /\ [n |-> n, r |-> round] \notin msgs
    /\ msgs' = msgs \cup {[n |-> n, r |-> round]}
    /\ round' = round
    /\ acked' = IF HasQuorum' THEN acked \cup {round} ELSE acked

Advance ==
    /\ HasQuorum
    /\ round < MaxRound
    /\ round' = round + 1
    /\ UNCHANGED <<msgs, acked>>

Next ==
    \/ \E n \in Nodes : Send(n)
    \/ Advance
    \/ UNCHANGED vars

AckedImpliesQuorum ==
    \A r \in acked : Cardinality({ m \in msgs : m.r = r }) >= 2
RoundBound == round <= MaxRound
====
