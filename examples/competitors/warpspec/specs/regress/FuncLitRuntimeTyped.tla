---- MODULE FuncLitRuntimeTyped ----
EXTENDS Naturals, Sequences
CONSTANT N
VARIABLE n, f
Init == n = 1 /\ f = [j \in 1..n |-> j]
Next == n < N /\ n' = n + 1 /\ f' = [j \in 1..n' |-> f[1] + j]
Inv == \A j \in DOMAIN f : f[j] <= 2 * N
TypeOK == n \in 1..N /\ f \in Seq(1..2*N) /\ Len(f) <= N
====
