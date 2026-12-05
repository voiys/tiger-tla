---- MODULE ComplexLtlBuggy ----
EXTENDS Integers
VARIABLES mode, x

vars == <<mode, x>>

Init == mode = "a" /\ x = 0

StepA == mode = "a" /\ mode' = "b" /\ x' = 1
StepB == mode = "b" /\ mode' = "a" /\ x' = 0

Next == StepA \/ StepB

Spec == Init /\ [][Next]_vars /\ WF_vars(StepA) /\ WF_vars(StepB)

\* Violated: mode oscillates forever so we never reach mode="b" /\ [](x = 1)
NeverStaysHigh == <>(mode = "b" /\ [](x = 1))
====
