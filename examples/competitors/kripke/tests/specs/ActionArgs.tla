------------------------------ MODULE ActionArgs ------------------------------
(* An action split from the next-state relation with an argument that is  *)
(* not constant: Step's v is x of each state the action is taken from, so *)
(* its value cannot be kept from one state to the next. TLC: x reaches 3, *)
(* where no step is enabled, a deadlock.                                   *)
EXTENDS Naturals

VARIABLE x

Init == x = 0

Step(s, v) ==
    /\ v < 3
    /\ x' = x + 1

Next == \E s \in {1, 2} : Step(s, x)

Spec == Init /\ [][Next]_x

=============================================================================
