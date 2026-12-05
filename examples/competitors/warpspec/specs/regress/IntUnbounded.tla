---- MODULE IntUnbounded ----
\* x counts down from Init's value and no invariant or CONSTRAINT bounds it: the default
\* encoding starts at 0 and stops with an overflow, and an explicit --int-bits gives x room
\* below 0 (the sweep's --int-bits 8 rerun), which reaches TLC's counts
EXTENDS Integers
VARIABLES x, y

Init == x = 0 /\ y = 3
Next == \/ x > -20 /\ x' = x - 1 /\ UNCHANGED y
        \/ y < 40 /\ y' = y + 2 /\ UNCHANGED x
====
