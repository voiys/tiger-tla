---- MODULE InternShapes ----
\* Values with no packed shape: nested sequences, a record holding one, filtered with a
\* LAMBDA, and invariants that test membership in infinite sets without listing them
EXTENDS Naturals, Integers, Sequences

VARIABLES q, r

Init == /\ q = << >>
        /\ r = [k |-> 0, xs |-> << >>]

Grow == /\ Len(q) < 3 /\ r.k > -4
        /\ \E i \in 1..2 : q' = Append(q, [j \in 1..i |-> j * Len(q)])
        /\ r' = [r EXCEPT !.k = @ - 1, !.xs = Append(@, Len(q))]

Prune == /\ q # << >>
         /\ q' = SelectSeq(Tail(q), LAMBDA x : Len(x) > 1)
         /\ UNCHANGED r

Next == Grow \/ Prune

TypeOK == /\ q \in Seq(Seq(Nat))
          /\ r \in [k : Int, xs : Seq(Nat)]
          /\ \A i \in DOMAIN q : q[i] # << >> /\ q[i][1] \in Int
====
