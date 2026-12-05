---- MODULE SymVariant ----
\* SYMMETRY over records whose fields vary by kind, alone and in a sequence: `from` and
\* `to` are packed as zero bits in a message that lacks them, and the permutation must leave
\* those bits zero rather than remap them as if they held the first process
EXTENDS Naturals, Sequences, TLC
CONSTANTS a, b, c
Procs == {a, b, c}
Msg == [kind : {"req"}, from : Procs, n : Nat] \cup [kind : {"ack"}, to : Procs]
VARIABLES chan, last, sent
TypeOK == /\ chan \in Seq(Msg) /\ Len(chan) <= 2
          /\ last \in Msg
          /\ sent \in 0..2
Init == /\ chan = <<>>
        /\ last = [kind |-> "ack", to |-> a]
        /\ sent = 0
Req(p) == /\ Len(chan) < 2
          /\ sent < 2
          /\ chan' = Append(chan, [kind |-> "req", from |-> p, n |-> sent])
          /\ sent' = sent + 1
          /\ UNCHANGED last
Ack == /\ chan # <<>>
       /\ LET m == Head(chan)
          IN /\ last' = IF m.kind = "req" THEN [kind |-> "ack", to |-> m.from] ELSE m
             /\ chan' = IF m.kind = "req" /\ Len(chan) < 2
                        THEN Append(Tail(chan), [kind |-> "ack", to |-> m.from])
                        ELSE Tail(chan)
       /\ UNCHANGED sent
Reset == /\ sent = 2 /\ chan = <<>>
         /\ sent' = 0
         /\ UNCHANGED <<chan, last>>
Next == Ack \/ Reset \/ \E p \in Procs : Req(p)
Perms == Permutations(Procs)
====
