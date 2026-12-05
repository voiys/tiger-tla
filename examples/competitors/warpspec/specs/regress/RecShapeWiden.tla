---- MODULE RecShapeWiden ----
\* log starts empty and no invariant types it, so its elements take the shape of the first
\* record Next appends. Ack appends a record with one more field, reachable only once sent
\* has widened past {}, so a later generation round meets it: log's elements are typed
\* again as an enum of the records appended, rather than overflowing at run time
EXTENDS Naturals, Sequences
VARIABLES sent, log
Init == sent = {} /\ log = <<>>
Range(s) == {s[i] : i \in 1..Len(s)}
Send(i) == /\ i \notin sent
           /\ sent' = sent \cup {i}
           /\ log' = Append(log, [kind |-> "Req", id |-> i])
Ack == \E i \in sent : /\ [kind |-> "Ack", id |-> i, ok |-> i = 1] \notin Range(log)
                       /\ log' = Append(log, [kind |-> "Ack", id |-> i, ok |-> i = 1])
                       /\ UNCHANGED sent
Next == (\E i \in 1..2 : Send(i)) \/ Ack
Short == Len(log) <= 4
====
