------------------------------- MODULE Bakery -------------------------------
EXTENDS Naturals

CONSTANT N, MaxNum

VARIABLES pc, num, flag, unchecked, max

Procs == 1..N

Before(i, j) == /\ num[i] > 0
                /\ (num[j] = 0 \/ num[i] < num[j] \/ (num[i] = num[j] /\ i < j))

TypeOK == /\ pc \in [Procs -> {"ncs", "e1", "e2", "e3", "e4", "cs", "exit"}]
          /\ num \in [Procs -> 0..MaxNum]
          /\ flag \in [Procs -> BOOLEAN]
          /\ unchecked \in [Procs -> SUBSET Procs]
          /\ max \in [Procs -> 0..MaxNum]

Init == /\ pc = [i \in Procs |-> "ncs"]
        /\ num = [i \in Procs |-> 0]
        /\ flag = [i \in Procs |-> FALSE]
        /\ unchecked = [i \in Procs |-> {}]
        /\ max = [i \in Procs |-> 0]

NCS(i) == /\ pc[i] = "ncs"
          /\ flag' = [flag EXCEPT ![i] = TRUE]
          /\ unchecked' = [unchecked EXCEPT ![i] = Procs \ {i}]
          /\ max' = [max EXCEPT ![i] = 0]
          /\ pc' = [pc EXCEPT ![i] = "e1"]
          /\ UNCHANGED num

E1(i) == /\ pc[i] = "e1"
         /\ IF unchecked[i] # {}
            THEN \E j \in unchecked[i] :
                   /\ unchecked' = [unchecked EXCEPT ![i] = @ \ {j}]
                   /\ max' = [max EXCEPT ![i] = IF num[j] > max[i] THEN num[j] ELSE max[i]]
                   /\ UNCHANGED <<pc, num, flag>>
            ELSE /\ max[i] < MaxNum
                 /\ num' = [num EXCEPT ![i] = max[i] + 1]
                 /\ pc' = [pc EXCEPT ![i] = "e2"]
                 /\ UNCHANGED <<flag, unchecked, max>>

E2(i) == /\ pc[i] = "e2"
         /\ flag' = [flag EXCEPT ![i] = FALSE]
         /\ unchecked' = [unchecked EXCEPT ![i] = Procs \ {i}]
         /\ pc' = [pc EXCEPT ![i] = "e3"]
         /\ UNCHANGED <<num, max>>

E3(i) == /\ pc[i] = "e3"
         /\ IF unchecked[i] # {}
            THEN \E j \in unchecked[i] :
                   /\ ~flag[j]
                   /\ Before(i, j)
                   /\ unchecked' = [unchecked EXCEPT ![i] = @ \ {j}]
                   /\ UNCHANGED <<pc, num, flag, max>>
            ELSE /\ pc' = [pc EXCEPT ![i] = "cs"]
                 /\ UNCHANGED <<num, flag, unchecked, max>>

CS(i) == /\ pc[i] = "cs"
         /\ pc' = [pc EXCEPT ![i] = "exit"]
         /\ UNCHANGED <<num, flag, unchecked, max>>

Exit(i) == /\ pc[i] = "exit"
           /\ num' = [num EXCEPT ![i] = 0]
           /\ pc' = [pc EXCEPT ![i] = "ncs"]
           /\ UNCHANGED <<flag, unchecked, max>>

Next == \E i \in Procs : NCS(i) \/ E1(i) \/ E2(i) \/ E3(i) \/ CS(i) \/ Exit(i)

MutualExclusion == \A i, j \in Procs : (i # j) => ~(pc[i] = "cs" /\ pc[j] = "cs")
=============================================================================
