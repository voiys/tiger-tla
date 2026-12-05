---- MODULE GuardedCase ----
\* A check in a CASE arm, an implication's consequent, a later conjunct or an \E body holds
\* only where TLC evaluates it: lease is a record only when it is not None, so reading its
\* field elsewhere would be TLC's error. A named function's domain check, a CASE without
\* OTHER whose arms cover every state, and an operator argument a recursive function reads
\* at every level (staged once) are evaluated as TLC does
EXTENDS Naturals, FiniteSets, Sequences
VARIABLES lease, n, s
CONSTANT None
Lease == [node : {1, 2}, counter : 0..3]
Avail == {k \in 1..3 : k \notin s}
Perms(S) ==
  LET p[t \in SUBSET S] == IF t = {} THEN {<<>>} ELSE UNION {{Append(q, x) : q \in p[t \ {x}]} : x \in t}
  IN p[S]
Twice[k \in 0..3] == 2 * k
Kind == CASE n = 0 -> "zero" [] n > 0 -> "pos"
TypeOK == lease \in Lease \cup {None} /\ n \in 0..3 /\ s \subseteq 1..3
Init == lease = None /\ n = 0 /\ s = {}
Grant(k) == /\ lease /= None => lease.counter < n
            /\ lease' = [node |-> k, counter |-> n]
            /\ UNCHANGED <<n, s>>
Drop == /\ lease /= None
        /\ CASE lease.node = 1 -> lease' = None [] lease.node = 2 -> lease' = None
        /\ UNCHANGED <<n, s>>
Tick == /\ n < 3
        /\ IF lease = None THEN TRUE ELSE lease.counter <= n
        /\ \E k \in {j \in 1..2 : lease /= None /\ lease.node = j} \cup {0} :
             n' = n + 1 - k * 0
        /\ UNCHANGED <<lease, s>>
Take == /\ Avail /= {}
        /\ \E q \in Perms(Avail) : Len(q) = Cardinality(Avail) /\ s' = s \cup {q[i] : i \in DOMAIN q}
        /\ UNCHANGED <<lease, n>>
Next == (\E k \in 1..2 : Grant(k)) \/ Drop \/ Tick \/ Take
Inv == /\ Twice[n] = n + n
       /\ (CASE lease = None -> TRUE [] OTHER -> lease.counter <= n)
       /\ Kind \in {"zero", "pos"}
====
