---- MODULE SubstScope ----
\* An INSTANCE's Init and Next assign the outer variable its variable is bound to; the cfg's
\* `Step <-[SubstCounter] Two` replaces Step in both instances only; `Seq <- Short` replaces
\* the built-in Seq
EXTENDS Naturals, Sequences
VARIABLES c1, c2, w
Two == 2
Step == 5
Short(S) == UNION {[1..n -> S] : n \in 0..2}
C1 == INSTANCE SubstCounter WITH ctr <- c1, Max <- 2
C2 == INSTANCE SubstCounter WITH ctr <- c2, Max <- 3
Init == C1!Init /\ C2!Init /\ w = <<>>
Next == \/ C1!Next /\ UNCHANGED <<c2, w>>
        \/ C2!Next /\ UNCHANGED <<c1, w>>
        \/ \E s \in Seq({Step}) : w' = s /\ UNCHANGED <<c1, c2>>
Inv == c1 \in {0, 2} /\ c2 \in {0, 2, 4} /\ Len(w) <= 2
====
