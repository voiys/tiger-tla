---- MODULE Unkept ----
(* Four small graphs in which a VIEW hides h, and a step of the graph TLC checks is a step of a state
   that the search did not keep (see Turns.tla, and docs/TLC_NOTES.md, "Temporal properties under a
   VIEW"). Each is a next-state relation of its own. Used by test/liveness.test.ts.

   Late: the state with x = 1 and h = 1 is not kept. It steps to x = 2, which the search meets later
   by another way; TLC has the node since the first, and Q1 fails while the states are found.

   Gone: Q2 fails at a node that is reached through a state that is not kept, and TLC cannot print
   the way there from the states it has: it drops the counterexample and goes on, the state it was
   expanding is missing in the graph of every property after Q2, and nothing fails.

   Back, Fore: a liveness counterexample that TLC cannot print: in Back the step back to the cycle's
   first state is missing after the states are printed, in Fore a step before that. *)
EXTENDS Naturals
VARIABLES x, h, y
vars == <<x, h, y>>
Init == x = 0 /\ h = 0 /\ y = 0
To(a, b) == x' = a /\ h' = b /\ y' = y
V == <<x, y>>
NoLimit == TRUE

L1 == x = 0 /\ To(1, 0)
L2 == x = 0 /\ To(3, 0)
L3 == x = 1 /\ h = 1 /\ To(2, 0)
L4 == x = 3 /\ To(1, 1)
L5 == x = 0 /\ To(5, 0)
L6 == x = 5 /\ To(6, 0)
L7 == x = 6 /\ To(2, 0)
L8 == x = 2 /\ To(2, 1 - h)
Late == Init /\ [][L1 \/ L2 \/ L3 \/ L4 \/ L5 \/ L6 \/ L7 \/ L8]_vars
Q1 == [](x = 3 => [](x # 2))

G1 == x = 0 /\ To(1, 0)
G2 == x = 0 /\ To(3, 0)
G3 == x = 0 /\ To(2, 0)
G4 == x = 2 /\ To(1, 0)
G5 == x = 2 /\ To(1, 1)
G6 == x = 1 /\ h = 1 /\ To(3, 0)
Gone == Init /\ [][G1 \/ G2 \/ G3 \/ G4 \/ G5 \/ G6]_vars
Q2 == [](x = 2 => [](h = 1 => [](x # 3)))
P2 == [](x = 2 => <>(x = 0))

B1 == x = 3 /\ h = 1 /\ x' = x /\ h' = 0 /\ y' = 1 - y
B2 == x = 1 /\ x' = 3 /\ h' = 1 /\ y' = y
B3 == x < 1 /\ h = 0 /\ x' = 1 /\ h' = 0 /\ y' = 1 - y
B4 == x < 3 /\ y = 0 /\ x' = 3 /\ h' = 1 /\ y' = 0
Back == Init /\ [][B1 \/ B2 \/ B3 \/ B4]_vars
P3 == <>[](y = 0) \/ []<>(h = 0 \/ x = 1)

F1 == x < 4 /\ x' = x /\ h' = 1 - h /\ y' = 0
F2 == x = 2 /\ x' = 3 /\ h' = 0 /\ y' = y
F3 == x # 4 /\ h = 1 /\ x' = 1 /\ h' = 0 /\ y' = y
F4 == x < 2 /\ h = 0 /\ x' = x + 1 /\ h' = h /\ y' = y
F5 == x # 1 /\ h = 1 /\ x' = 2 /\ h' = 1 - h /\ y' = 0
Fore == Init /\ [][F1 \/ F2 \/ F3 \/ F4 \/ F5]_vars /\ WF_h(F1) /\ SF_<<x, y>>(F3)
P4 == [](y = 0 => [](h = 1 => [](x = 3)))
====
