---------------------------- MODULE Live ----------------------------
\* Liveness: weak and strong fairness, []<>, <>[], action predicates
\* and the counterexamples of a violation, a cycle or stuttering.
EXTENDS Naturals

VARIABLES x, y
vars == <<x, y>>

Init == x = 0 /\ y = 0
Inc  == x < 2 /\ x' = x + 1 /\ UNCHANGED y
Wrap == x = 2 /\ x' = 0 /\ UNCHANGED y
Flip == y' = 1 - y /\ UNCHANGED x
Jump == y = 1 /\ x # 2 /\ x' = 2 /\ UNCHANGED y
Next == Inc \/ Wrap \/ Flip \/ Jump

Spec       == Init /\ [][Next]_vars
WeakSpec   == Spec /\ WF_vars(Inc \/ Wrap)
WeakJump   == Spec /\ WF_vars(Flip) /\ WF_vars(Jump)
StrongJump == Spec /\ WF_vars(Flip) /\ SF_vars(Jump)

Visits == []<>(x = 2)
Moves  == []<><<Inc \/ Wrap>>_vars
Settle == <>[](x = 2)
Leads  == (x = 1) ~> (x = 2)
FlipsAfter == (x = 2) ~> (y = 1)
Stays  == [](x = 2 => [](x = 2))
WrapsAt2 == [](x = 2 => <><<Wrap>>_vars)

\* TLC's implied invariants and inits: checked as safety, not liveness.
Below   == (x \in 0..2) /\ [](x < 2)
StartAt == x = 1

\* True of every behavior. The finite behavior to x = 2 settles the <> of
\* its negation, <>(x = 2) /\ []<>(x \notin 0..2), and is no counterexample.
Holds  == <>(x = 2) => <>[](x \in 0..2)
======================================================================
