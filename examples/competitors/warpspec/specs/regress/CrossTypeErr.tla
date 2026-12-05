---- MODULE CrossTypeErr ----
\* TLC stops on comparing a tuple with a string or an integer once it reaches the
\* comparison, so the error is raised only from the state where the guard before it holds
EXTENDS Naturals
CONSTANT m
VARIABLES x, n
Init == x = <<1>> /\ n = 0
Next == /\ n < 3
        /\ n' = n + 1
        /\ x' = x
        /\ (n = 2 => x # "a")
NextOk == n < 3 /\ n' = n + 1 /\ x' = x
InvTup == n < 3 \/ x = 3
InvOk == x # m
====
