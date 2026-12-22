---- MODULE RecLetLift ----
EXTENDS Naturals, Sequences

VARIABLES seq, best

vars == <<seq, best>>

MinPos(s) ==
    LET n == Len(s)
        lim == n
        base == 1
        step == 1
        zero == 0
        RECURSIVE Cmp(_, _, _)
        Cmp(i, j, k) ==
            IF k = n THEN i
            ELSE LET ai == s[((i + k - base) % n) + base]
                     aj == s[((j + k - base) % n) + base]
                 IN IF ai < aj THEN i
                    ELSE IF ai > aj THEN j
                    ELSE Cmp(i, j, k + step)
        RECURSIVE Scan(_, _)
        Scan(cur, idx) ==
            IF idx > lim THEN cur
            ELSE Scan(Cmp(cur, idx, zero), idx + step)
    IN Scan(base, base + step)

Init ==
    /\ seq \in [1..4 -> 0..2]
    /\ best = MinPos(seq)

Rotate ==
    /\ seq' = [i \in 1..4 |-> seq[(i % 4) + 1]]
    /\ best' = MinPos(seq')

Next == Rotate \/ UNCHANGED vars

BestValid == best \in 1..4
BestIsMin ==
    \A j \in 1..4 :
        seq[best] <= seq[j]
====
