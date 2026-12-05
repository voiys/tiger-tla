---------------------------- MODULE SnapshotFold ----------------------------
(* A marker snapshot of money moving between nodes over FIFO inboxes. Each   *)
(* node's snapshot is NULL until it records one, then a record, so the       *)
(* variable holds NULL or one of many records; the invariant sums it with a  *)
(* fold that takes one CHOOSE'd member off a runtime set per call            *)
EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS Nodes, Tokens, NULL

VARIABLES bal, inbox, snap, spent
vars == <<bal, inbox, snap, spent>>

Fold(op(_, _), set, base) ==
    LET f[s \in SUBSET set] ==
        IF s = {} THEN base
        ELSE LET x == CHOOSE x \in s : TRUE IN op(x, f[s \ {x}])
    IN f[set]
SumSeq(seq) == Fold(LAMBDA i, a : seq[i] + a, DOMAIN seq, 0)

Start == 4

Init ==
    /\ bal = [n \in Nodes |-> Start]
    /\ inbox = [n \in Nodes |-> <<>>]
    /\ snap = [n \in Nodes |-> NULL]
    /\ spent = {}

Markers(n, to) ==
    [m \in Nodes |-> IF m \in to
                     THEN Append(inbox[m], [kind |-> "marker", amt |-> 0, src |-> n])
                     ELSE inbox[m]]

Send(t, a, b, k) ==
    /\ t \notin spent
    /\ bal[a] >= k
    /\ bal' = [bal EXCEPT ![a] = @ - k]
    /\ inbox' = [inbox EXCEPT ![b] = Append(@, [kind |-> "money", amt |-> k, src |-> a])]
    /\ spent' = spent \cup {t}
    /\ UNCHANGED snap

Record(n) ==
    /\ snap[n] = NULL
    /\ snap' = [snap EXCEPT ![n] = [waiting |-> Nodes \ {n}, got |-> <<>>, bal |-> bal[n]]]
    /\ inbox' = Markers(n, Nodes \ {n})
    /\ UNCHANGED <<bal, spent>>

Receive(n) ==
    /\ inbox[n] /= <<>>
    /\ LET m == Head(inbox[n]) IN
       IF m.kind = "marker"
       THEN IF snap[n] = NULL
            THEN /\ snap' = [snap EXCEPT ![n] =
                       [waiting |-> Nodes \ {n, m.src}, got |-> <<>>, bal |-> bal[n]]]
                 /\ inbox' = [Markers(n, Nodes \ {n}) EXCEPT ![n] = Tail(@)]
                 /\ UNCHANGED bal
            ELSE /\ snap' = [snap EXCEPT ![n].waiting = @ \ {m.src}]
                 /\ inbox' = [inbox EXCEPT ![n] = Tail(@)]
                 /\ UNCHANGED bal
       ELSE /\ bal' = [bal EXCEPT ![n] = @ + m.amt]
            /\ inbox' = [inbox EXCEPT ![n] = Tail(@)]
            /\ snap' = IF snap[n] /= NULL /\ m.src \in snap[n].waiting
                       THEN [snap EXCEPT ![n].got = Append(@, m.amt)]
                       ELSE snap
    /\ UNCHANGED spent

Next ==
    \/ \E t \in Tokens, a, b \in Nodes, k \in 1..2 : a /= b /\ Send(t, a, b, k)
    \/ \E n \in Nodes : Record(n) \/ Receive(n)

Spec == Init /\ [][Next]_vars /\ \A n \in Nodes : WF_vars(Receive(n)) /\ WF_vars(Record(n))

\* no node need ever record, so the snapshot may never finish
SpecUnfair == Init /\ [][Next]_vars /\ \A n \in Nodes : WF_vars(Receive(n))

Finished == \A n \in Nodes : snap[n] /= NULL /\ snap[n].waiting = {}

SnapshotSum ==
    Fold(LAMBDA n, a : snap[n].bal + SumSeq(snap[n].got) + a, Nodes, 0)

Conserved == ~Finished \/ SnapshotSum = Start * Cardinality(Nodes)

Terminates == <>Finished

Symmetry == Permutations(Tokens)
=============================================================================
