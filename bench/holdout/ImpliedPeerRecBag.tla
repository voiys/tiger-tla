---- MODULE ImpliedPeerRecBag ----
EXTENDS Integers, FiniteSets, Bags, BagsExt

Node == 0..2
PlMsg == [type |-> "pl"]

VARIABLES active, cnt, net

vars == <<active, cnt, net>>

tok ==
  LET p == CHOOSE n \in Node : \E m \in DOMAIN net[n] : m.type = "tok"
      m == CHOOSE x \in DOMAIN net[p] : x.type = "tok"
  IN [pos |-> p, q |-> m.q]

pend == [n \in Node |-> IF PlMsg \in DOMAIN net[n] THEN net[n][PlMsg] ELSE 0]

Init ==
  /\ active = [n \in Node |-> TRUE]
  /\ cnt = [n \in Node |-> 0]
  /\ net = [n \in Node |-> IF n = 2 THEN SetToBag({[type |-> "tok", q |-> 0]}) ELSE EmptyBag]

Send(i) ==
  /\ active[i]
  /\ cnt[i] < 1
  /\ \E j \in Node \ {i} :
       /\ cnt' = [cnt EXCEPT ![i] = @ + 1]
       /\ net' = [net EXCEPT ![j] = BagAdd(@, PlMsg)]
       /\ UNCHANGED active

Recv(i) ==
  /\ PlMsg \in DOMAIN net[i]
  /\ active' = [active EXCEPT ![i] = TRUE]
  /\ cnt' = [cnt EXCEPT ![i] = @ - 1]
  /\ net' = [net EXCEPT ![i] = BagRemove(@, PlMsg)]

Deactivate(i) ==
  /\ active[i]
  /\ active' = [active EXCEPT ![i] = FALSE]
  /\ UNCHANGED <<cnt, net>>

PassTok(i) ==
  /\ i > 0
  /\ ~active[i]
  /\ \E m \in DOMAIN net[i] :
       /\ m.type = "tok"
       /\ net' = [net EXCEPT ![i] = BagRemove(@, m),
                             ![i - 1] = BagAdd(@, [type |-> "tok", q |-> m.q + cnt[i]])]
       /\ UNCHANGED <<active, cnt>>

RestartTok ==
  /\ ~active[0]
  /\ \E m \in DOMAIN net[0] :
       /\ m.type = "tok"
       /\ net' = [net EXCEPT ![0] = BagRemoveAll(@, m),
                             ![2] = BagAdd(@, [type |-> "tok", q |-> 0])]
       /\ UNCHANGED <<active, cnt>>

Next == (\E i \in Node : Send(i) \/ Recv(i) \/ Deactivate(i) \/ PassTok(i)) \/ RestartTok

AbsNext ==
  \/ (\E i \in Node : \E j \in Node \ {i} :
        /\ cnt' = [cnt EXCEPT ![i] = @ + 1]
        /\ pend' = [pend EXCEPT ![j] = @ + 1]
        /\ UNCHANGED <<active, tok>>)
  \/ (\E i \in Node :
        /\ pend[i] > 0
        /\ active' = [active EXCEPT ![i] = TRUE]
        /\ cnt' = [cnt EXCEPT ![i] = @ - 1]
        /\ pend' = [pend EXCEPT ![i] = @ - 1]
        /\ UNCHANGED tok)
  \/ (\E i \in Node : active' = [active EXCEPT ![i] = FALSE] /\ UNCHANGED <<cnt, pend, tok>>)
  \/ (\E i \in Node :
        /\ i > 0 /\ tok.pos = i
        /\ tok' = [pos |-> i - 1, q |-> tok.q + cnt[i]]
        /\ UNCHANGED <<active, cnt, pend>>)
  \/ (/\ tok.pos = 0
      /\ tok' = [pos |-> 2, q |-> 0]
      /\ UNCHANGED <<active, cnt, pend>>)

AbsSpec == [][AbsNext]_<<active, cnt, pend, tok>>
====
