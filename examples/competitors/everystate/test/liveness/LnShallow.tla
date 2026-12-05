---- MODULE LnShallow ----
(* A large state space (2 * (M+1)^K states) with a liveness violation two states from the initial
   state: x flips for ever, so <>[](x = 1) is false. Used by test/lncheck.test.ts: with periodic
   liveness checking (TLC's default, -lncheck default) the run stops long before the state space is
   complete; with -lncheck final it is found at the end. *)
EXTENDS Naturals
CONSTANTS K, M
VARIABLES x, c
vars == <<x, c>>
Init == x = 0 /\ c = [i \in 1..K |-> 0]
Flip == x' = 1 - x /\ UNCHANGED c
Inc(i) == c[i] < M /\ c' = [c EXCEPT ![i] = @ + 1] /\ UNCHANGED x
Next == Flip \/ \E i \in 1..K : Inc(i)
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Stable == <>[](x = 1)
Flips == []<>(x = 1)
Toggle == (x = 0) ~> (x = 1)
(* Safety-shaped temporal properties: a counterexample is a finite behaviour. Without fairness
   (NoFair) TLC reports one during the search, when the state that completes it is expanded. *)
NoFair == Init /\ [][Next]_vars
NoSix == [](c[1] = 4 => [](c[1] # 6))
NoBack == [](c[1] = 3 => [](c[1] # 1))
====
