---- MODULE TrainSafety ----
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS N, MaxQ

VARIABLES pc, inbox, state, log, round

vars == <<pc, inbox, state, log, round>>

Procs == 1..N

Init ==
    /\ pc = [i \in Procs |-> "init"]
    /\ inbox = [i \in Procs |-> <<>>]
    /\ state = [i \in Procs |-> [val |-> 0, active |-> TRUE]]
    /\ log = {}
    /\ round = 0

Start(i) ==
    /\ pc[i] = "init"
    /\ pc' = [pc EXCEPT ![i] = "work"]
    /\ inbox' = [inbox EXCEPT ![i] = Append(@, round % 3)]
    /\ UNCHANGED <<state, log, round>>

Work(i) ==
    /\ pc[i] = "work"
    /\ Len(inbox[i]) > 0
    /\ LET msg == Head(inbox[i])
           nxt == (i % N) + 1
       IN
        /\ state' = [state EXCEPT ![i].val = (@ + msg + 1) % 4]
        /\ IF Len(inbox[nxt]) < MaxQ
           THEN inbox' = [inbox EXCEPT ![i] = Tail(@), ![nxt] = Append(@, (msg + 1) % 3)]
           ELSE inbox' = [inbox EXCEPT ![i] = Tail(@)]
        /\ log' = log \cup {[who |-> i, v |-> msg]}
        /\ round' = (round + 1) % 3
        /\ pc' = [pc EXCEPT ![i] = IF state[i].val = 2 THEN "done" ELSE "work"]

Reset(i) ==
    /\ pc[i] = "done"
    /\ pc' = [pc EXCEPT ![i] = "init"]
    /\ state' = [state EXCEPT ![i].active = ~@]
    /\ UNCHANGED <<inbox, log, round>>

Step(i) == Start(i) \/ Work(i) \/ Reset(i)

Next == \E i \in Procs : Step(i)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ pc \in [Procs -> {"init", "work", "done"}]
    /\ inbox \in [Procs -> Seq(0..2)]
    /\ state \in [Procs -> [val : 0..3, active : BOOLEAN]]
    /\ round \in 0..2

Constraint == Cardinality(log) <= 3
====
