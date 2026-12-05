---- MODULE Padded ----
(* Large states that share nothing (issue 101): N counters that each go up to K, under weak fairness
   of every one, and a payload of P slots in which each counter has its own. `last` says who stepped,
   and the VIEW leaves it out. The temporal property needs no state once the search has evaluated
   its predicate in it: WF_vars(Step(c)) is decided by the steps the search takes. With `Half` one
   counter may stop for ever, and with `Lazy` all of them may.
   Used by test/liveness.test.ts. *)
EXTENDS Naturals, TLC
CONSTANTS N, K, P
VARIABLES count, last, pad
vars == <<count, last, pad>>
C == 1..N
Init == count = [c \in C |-> 0] /\ last = 0 /\ pad = [i \in 1..P |-> 0]
Step(c) == /\ count[c] < K
           /\ count' = [count EXCEPT ![c] = @ + 1]
           /\ last' = c
           /\ pad' = [pad EXCEPT ![1 + (c % P)] = count[c] + 1]
Done == \A c \in C : count[c] = K
Next == (\E c \in C : Step(c)) \/ (Done /\ UNCHANGED vars)
Lazy == Init /\ [][Next]_vars
Fair == Lazy /\ \A c \in C : WF_vars(Step(c))
Half == Lazy /\ \A c \in C \ {1} : WF_vars(Step(c))
Finishes == <>Done
Grows == \A c \in C : [](count[c] = 1 => <>(pad[1 + (c % P)] = 2))
\* (a property of the initial states: its predicates are evaluated on kept states, where it asks)
Starts == last = 0 => <>Done
\* (a predicate with an effect, which only its LET shows: it is evaluated on kept states too)
Says == LET Told == PrintT(<<"count", count[1]>>) IN <>[](Told /\ Done)
View == <<count, pad>>
NoLimit == TRUE
====
