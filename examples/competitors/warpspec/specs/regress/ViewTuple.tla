------------------------------ MODULE ViewTuple ------------------------------
\* log and clock grow without bound, but View keeps only pc, inbox and the length
\* of log modulo 3, so TLC explores one state per view: the first it reaches
EXTENDS Naturals, Sequences

Procs == {"a", "b"}

VARIABLES pc, inbox, log, clock

Init == pc = [p \in Procs |-> "idle"] /\ inbox = {} /\ log = <<>> /\ clock = 0

Send(p) == /\ pc[p] = "idle"
           /\ pc' = [pc EXCEPT ![p] = "sent"]
           /\ inbox' = inbox \cup {p}
           /\ log' = Append(log, p)
           /\ clock' = clock + 1

Recv(p) == /\ p \in inbox
           /\ pc' = [pc EXCEPT ![p] = "idle"]
           /\ inbox' = inbox \ {p}
           /\ UNCHANGED log
           /\ clock' = clock + 1

Next == \E p \in Procs : Send(p) \/ Recv(p)

View == <<pc, inbox, Len(log) % 3>>

Inv == \A p \in inbox : pc[p] = "sent"
=============================================================================
