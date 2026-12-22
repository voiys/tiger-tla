---- MODULE FoldDomRecSet ----
EXTENDS Naturals, Sequences, Functions

CONSTANTS Procs, Budget

VARIABLES weight, msgs

vars == <<weight, msgs>>

Add(a, b) == a + b

RECURSIVE SumSeqs(_, _)
SumSeqs(fun, set) ==
    IF set = {} THEN 0
    ELSE LET p == CHOOSE x \in set : TRUE
         IN Add(FoldFunction(Add, 0, fun[p]), SumSeqs(fun, set \ {p}))

TotalWeight == Add(FoldFunction(Add, 0, weight), SumSeqs(msgs, Procs))

Init ==
    /\ weight = [p \in Procs |-> IF p = 1 THEN Budget ELSE 0]
    /\ msgs = [p \in Procs |-> <<>>]

Send(src, dst) ==
    /\ src # dst
    /\ weight[src] > 0
    /\ weight' = [weight EXCEPT ![src] = @ - 1]
    /\ msgs' = [msgs EXCEPT ![dst] = Append(@, 1)]

Recv(p) ==
    /\ Len(msgs[p]) > 0
    /\ weight' = [weight EXCEPT ![p] = @ + Head(msgs[p])]
    /\ msgs' = [msgs EXCEPT ![p] = Tail(@)]

Next ==
    \/ \E a, b \in Procs : Send(a, b)
    \/ \E p \in Procs : Recv(p)
    \/ UNCHANGED vars

Conserved == TotalWeight = Budget
NonNeg == \A p \in Procs : weight[p] >= 0
====
