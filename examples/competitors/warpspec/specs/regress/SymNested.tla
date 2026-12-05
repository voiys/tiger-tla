---- MODULE SymNested ----
\* SYMMETRY over nested compound values: a sequence of messages whose fields vary by kind
\* (a field one kind lacks is packed as zero and must stay so), per-process inboxes of
\* records holding sets of processes, and a sequence of functions on the processes
EXTENDS Naturals, Sequences, TLC
CONSTANTS a, b, c
Procs == {a, b, c}
Msg == [kind : {"req"}, from : Procs] \cup [kind : {"ack"}, from : Procs, to : Procs]
VARIABLES net, inbox, votes
TypeOK == /\ net \in Seq(Msg) /\ Len(net) <= 2
          /\ inbox \in [Procs -> Seq([src : Procs, seen : SUBSET Procs])]
          /\ \A p \in Procs : Len(inbox[p]) <= 1
          /\ votes \in Seq([Procs -> BOOLEAN]) /\ Len(votes) <= 1
Init == /\ net = <<>>
        /\ inbox = [p \in Procs |-> <<>>]
        /\ votes = <<>>
Req(p) == /\ Len(net) < 2
          /\ net' = Append(net, [kind |-> "req", from |-> p])
          /\ UNCHANGED <<inbox, votes>>
Ack(p) == /\ net # <<>>
          /\ Head(net).kind = "req"
          /\ Head(net).from # p
          /\ net' = Append(Tail(net), [kind |-> "ack", from |-> p, to |-> Head(net).from])
          /\ UNCHANGED <<inbox, votes>>
Deliver == /\ net # <<>>
           /\ Head(net).kind = "ack"
           /\ Len(inbox[Head(net).to]) < 1
           /\ inbox' = [inbox EXCEPT ![Head(net).to] =
                          Append(@, [src |-> Head(net).from, seen |-> {Head(net).from, Head(net).to}])]
           /\ net' = Tail(net)
           /\ UNCHANGED votes
Read(p) == /\ inbox[p] # <<>>
           /\ votes = <<>>
           /\ votes' = <<[q \in Procs |-> q \in Head(inbox[p]).seen]>>
           /\ inbox' = [inbox EXCEPT ![p] = Tail(@)]
           /\ UNCHANGED net
Clear == /\ votes # <<>>
         /\ votes' = <<>>
         /\ UNCHANGED <<net, inbox>>
Next == Deliver \/ Clear \/ \E p \in Procs : Req(p) \/ Ack(p) \/ Read(p)
Perms == Permutations(Procs)
====
