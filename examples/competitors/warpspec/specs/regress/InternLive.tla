---- MODULE InternLive ----
\* Liveness over a variable held as interned handles: a queue of sequences that grows to
\* three and then empties, with temporal atoms that read the arena
EXTENDS Naturals, Sequences, TLC
VARIABLE q
vars == <<q>>

Init == q = << >>
Grow == Len(q) < 3 /\ q' = Append(q, [j \in 1..Len(q) |-> j])
Drain == Len(q) = 3 /\ q' = << >>
Next == Grow \/ Drain

Fair == Init /\ [][Next]_vars /\ WF_vars(Next)

TypeOK == q \in Seq(Seq(Nat))
Full == <>(Len(q) = 3)
Empties == []<>(q = << >>)
HoldsPair == <>(\E i \in DOMAIN q : q[i] = <<1, 2>>)
Steps == [][Len(q') = Len(q) + 1 \/ q' = << >>]_vars
NeverFull == <>[](Len(q) < 3)
\* the search's other cfg features over the same arena-held variable
Short == q # <<<<>>, <<1>>, <<1, 2>>>>
NoDrain == Len(q') >= Len(q)
Empty == q = << >>
Counted == TLCGet("distinct") = 4
====
