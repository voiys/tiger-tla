---- MODULE NestParam ----
\* A nested module instantiated with parameters that name its variables, as diskpaxos'
\* IS(chosen, allInput) == INSTANCE Inner, so IS(a, b)!Step assigns a and b; and operator
\* constants substituted by a LAMBDA and by an operator's name
EXTENDS Naturals
CONSTANT Limit
VARIABLES a, b, n, m

---- MODULE Inner ----
EXTENDS Naturals
CONSTANTS Lim, Allow(_, _)
VARIABLES cnt, last
Step == /\ cnt < Lim
        /\ Allow(cnt, last)
        /\ cnt' = cnt + 1
        /\ last' = cnt
Low == cnt <= Lim
Pass(F(_, _)) == F(cnt, last)
====

Far(p, q) == p + q < 2 * Limit
IS(cnt, last) == INSTANCE Inner WITH Lim <- Limit, Allow <- LAMBDA p, q : p >= q
J == INSTANCE Inner WITH cnt <- n, last <- m, Lim <- Limit + 1, Allow <- Far

Init == a = 0 /\ b = 0 /\ n = 0 /\ m = 0
Next == \/ IS(a, b)!Step /\ UNCHANGED <<n, m>>
        \/ IS(b, a)!Step /\ UNCHANGED <<n, m>>
        \/ J!Step /\ UNCHANGED <<a, b>>
Inv == /\ IS(a, b)!Low /\ IS(b, a)!Low /\ J!Low
       /\ J!Pass(Far) = Far(n, m)
       /\ IS(a, b)!Pass(LAMBDA p, q : p >= q) = (a >= b)
====
