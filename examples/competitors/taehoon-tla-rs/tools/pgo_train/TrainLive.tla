---- MODULE TrainLive ----
EXTENDS Naturals, FiniteSets

CONSTANTS N

VARIABLES turn, val, flag

vars == <<turn, val, flag>>

Procs == 1..N

Init ==
    /\ turn = 1
    /\ val = [i \in Procs |-> 0]
    /\ flag = [i \in Procs |-> FALSE]

Work(i) ==
    /\ val[i] < 2
    /\ val' = [val EXCEPT ![i] = @ + 1]
    /\ flag' = [flag EXCEPT ![i] = ~@]
    /\ UNCHANGED turn

Advance(i) ==
    /\ turn = i
    /\ turn' = (i % N) + 1
    /\ val' = [val EXCEPT ![i] = 0]
    /\ flag' = [flag EXCEPT ![i] = ~@]

Next == \E i \in Procs : Work(i) \/ Advance(i)

Spec == Init /\ [][Next]_vars /\ (\A i \in Procs : WF_vars(Advance(i)))

TypeOK ==
    /\ turn \in Procs
    /\ val \in [Procs -> 0..2]
    /\ flag \in [Procs -> BOOLEAN]

FairTurns ==
    /\ []<>(turn = 1)
    /\ []<>(turn = 2)
    /\ []<>(turn = 3)
    /\ []<>(turn = 4)
====
