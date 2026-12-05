---- MODULE Marked ----
(* What does not fit in a truth value when the search evaluates the predicates of the temporal
   properties itself and keeps no states: x is a number and then a string, so comparing <<x, pc>>
   with its value after B or C fails (comparing <<pc, x>> does not: pc differs first), and f[pc]
   has no value where pc = 2. A check that asks for such a value finds the state again and reports
   the failure there, as a check on kept states does; one that does not ask is not disturbed.
   Used by test/liveness.test.ts. *)
EXTENDS Naturals
VARIABLES x, pc
xp == <<x, pc>>
px == <<pc, x>>
Init == x = 0 /\ pc = 0
A == pc = 0 /\ pc' = 1 /\ x' = 1
B == pc = 1 /\ pc' = 2 /\ x' = "a"
C == pc = 2 /\ pc' = 0 /\ x' = 0
Next == A \/ B \/ C
Spec == Init /\ [][Next]_xp
Weak == Spec /\ WF_xp(A) /\ WF_xp(B) /\ WF_xp(C)
Strong == Spec /\ SF_xp(A) /\ SF_xp(B) /\ SF_xp(C)
ByPc == Spec /\ SF_px(A) /\ SF_px(B) /\ SF_px(C)
f == [i \in 0..1 |-> i]
Never == <>(pc = 3)
Round == []<>(pc = 0)
Table == <>(f[pc] = 5)
Early == <>(pc = 1 /\ f[pc] = 1)
NoLimit == TRUE
====
