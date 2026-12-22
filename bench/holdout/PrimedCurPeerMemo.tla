---- MODULE PrimedCurPeerMemo ----
EXTENDS Naturals, FiniteSets, Sequences

CONSTANTS Nodes, MaxRound

VARIABLES msgs, acked, round, hist

vars == <<msgs, acked, round, hist>>

OkMsgs == { m \in msgs : m.r = round }
HasQuorum == Cardinality(OkMsgs) >= 2

Init ==
    /\ msgs = {}
    /\ acked = {}
    /\ round = 0
    /\ hist = [k \in {} |-> {}]

Send(n) ==
    /\ [n |-> n, r |-> round] \notin msgs
    /\ msgs' = msgs \cup {[n |-> n, r |-> round]}
    /\ round' = round
    /\ acked' = IF HasQuorum' THEN acked \cup {round} ELSE acked
    /\ UNCHANGED hist

Advance ==
    /\ HasQuorum
    /\ round < MaxRound
    /\ round' = round + 1
    /\ hist' = [x \in DOMAIN hist \cup {round} |-> IF x = round THEN OkMsgs ELSE hist[x]]
    /\ UNCHANGED <<msgs, acked>>

Next ==
    \/ \E n \in Nodes : Send(n)
    \/ Advance
    \/ UNCHANGED vars

AckedImpliesQuorum ==
    \A r \in acked : Cardinality({ m \in msgs : m.r = r }) >= 2
RoundBound == round <= MaxRound /\ Cardinality(DOMAIN hist) = round
====
