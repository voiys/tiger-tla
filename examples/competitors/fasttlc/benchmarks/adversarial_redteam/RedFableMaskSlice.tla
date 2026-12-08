---- MODULE RedFableMaskSlice ----
EXTENDS Integers
CONSTANT N
ASSUME N \in Nat /\ N > 1
VARIABLES a, b, c
Check(P(_)) == P(0)
GetC == c
Max(S) == CHOOSE v \in S : \A w \in S : v >= w
Init == a = 0 /\ b = 0 /\ c = 0
IncA == a' = (a + 1) % 2 /\ UNCHANGED <<b, c>>
IncB == b' = (b + 1) % 3 /\ UNCHANGED <<a, c>>
IncC == c < N + 1 /\ c' = c + 1 /\ UNCHANGED <<a, b>>
Next == IncA \/ IncB \/ IncC
InvChoose == Max({a, b}) <= 2
InvIf == IF a = 1 THEN b <= 2 ELSE GetC <= N + 1
InvHO == LET Q(z) == z + GetC < N + 1 IN Check(Q)
====
