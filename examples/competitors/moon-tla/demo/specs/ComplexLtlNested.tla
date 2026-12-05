---- MODULE ComplexLtlNested ----
EXTENDS Integers
VARIABLES phase, count

vars == <<phase, count>>

Init ==
    /\ phase = "boot"
    /\ count = 0

WarmUp ==
    /\ phase = "boot"
    /\ count < 2
    /\ count' = count + 1
    /\ UNCHANGED phase

GoLive ==
    /\ phase = "boot"
    /\ count = 2
    /\ phase' = "live"
    /\ UNCHANGED count

TickLive ==
    /\ phase = "live"
    /\ count' = IF count = 2 THEN 3 ELSE 2
    /\ UNCHANGED phase

Next == WarmUp \/ GoLive \/ TickLive

Spec == Init /\ [][Next]_vars /\ WF_vars(WarmUp) /\ WF_vars(GoLive) /\ WF_vars(TickLive)

NestedGoal == <>(phase = "live" /\ [](count >= 2))
RecurrenceImpliesStable == ([]<>(count = 3)) => (<>[](phase = "live"))
====
