---- MODULE Ring ----
(* A deep graph: x goes round N values, and the last one may flip y. The counterexample of Stays goes
   through every state of a round, and each of them lies at the end of a long way from the initial
   state. A check without the states finds them again by those ways, which the states of a
   counterexample share: taking each from the start made this quadratic in N.
   Used by test/liveness.test.ts. *)
EXTENDS Naturals
CONSTANT N
VARIABLES x, y
vars == <<x, y>>
Init == x = 0 /\ y = 0
Step == x' = (x + 1) % N /\ y' = y
Flip == x = N - 1 /\ y' = 1 - y /\ x' = x
Next == Step \/ Flip
Spec == Init /\ [][Next]_vars /\ WF_vars(Step)
Stays == <>[](x < N - 1)
NoLimit == TRUE
====
