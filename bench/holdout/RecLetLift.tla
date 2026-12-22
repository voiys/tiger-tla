---- MODULE RecLetLift ----
EXTENDS Naturals, Sequences

VARIABLES seq, best

vars == <<seq, best>>

ScoreOf(s) ==
    LET n == Len(s)
        lim == n
        base == 1
        step == 1
        zero == 0
        RECURSIVE Score(_, _)
        Score(idx, acc) ==
            IF idx > lim THEN acc
            ELSE Score(idx + step, acc * (n - base + step) + s[idx] + zero)
    IN Score(base, zero)

Init ==
    /\ seq \in [1..4 -> 0..2]
    /\ best = ScoreOf(seq)

Rotate ==
    /\ seq' = [i \in 1..4 |-> seq[(i % 4) + 1]]
    /\ best' = ScoreOf(seq')

Next == Rotate \/ UNCHANGED vars

BestValid == best >= 0
BestBound == best < 512
====
