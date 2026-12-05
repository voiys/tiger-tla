---------------------------- MODULE Detect ----------------------------
\* ENABLED of an instance's action that assigns a variable the INSTANCE
\* substitutes with an expression (`seen <- flag = 1`): as TLC, the
\* assignment is to the substituted variable itself. And a theorem's
\* statement used as an expression (`Positive!:`).
EXTENDS Naturals

VARIABLES on, flag

THEOREM Positive == 1 > 0
ASSUME Positive!:

Init == on \in BOOLEAN /\ flag = 0
Next == \/ ~on /\ flag' = 1 /\ UNCHANGED on
        \/ on /\ on' = FALSE /\ UNCHANGED flag
Spec == Init /\ [][Next]_<<on, flag>> /\ WF_<<on, flag>>(~on /\ flag' = 1 /\ UNCHANGED on)

A == INSTANCE DetectAbs WITH seen <- flag = 1
Refines == A!Spec
======================================================================
