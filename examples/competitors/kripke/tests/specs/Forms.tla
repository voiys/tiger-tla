------------------------------- MODULE Forms -------------------------------
\* Two forms of one value (1..3 and {1, 2, 3}) in the queue: each state keeps
\* the form its action made, as TLC prints it.
EXTENDS Naturals, TLC
VARIABLES x, y, n
Init == x = {} /\ y = "" /\ n = 0
Next == \/ n = 0 /\ n' = 1 /\ x' = 1..3 /\ y' = ""
        \/ n = 0 /\ n' = 2 /\ x' = {1, 2, 3} /\ y' = ""
        \/ n \in {1, 2} /\ n' = n + 10 /\ y' = ToString(x) /\ UNCHANGED x
Shown == (n = 12 => y = "{1, 2, 3}") /\ (n = 11 => y = "1..3")
=============================================================================
