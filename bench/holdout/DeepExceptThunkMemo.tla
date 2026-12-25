---- MODULE DeepExceptThunkMemo ----
EXTENDS Integers, FiniteSets, Sequences

Node == {1, 2}
Slot == {1, 2, 3}
Range(s) == {s[i] : i \in 1..Len(s)}

VARIABLES node, msgs, log, req

Init ==
  /\ node = [r \in Node |-> [bal |-> 0,
                             slots |-> [s \in Slot |-> [st |-> "E", vote |-> [b |-> 0, v |-> 0]]]]]
  /\ msgs = {}
  /\ log = <<>>
  /\ req = 0

TypeOK ==
  /\ Cardinality(Range(log)) = Len(log)
  /\ Len(log) <= 3

PickFree == CHOOSE s \in Slot : \A r \in Node : node[r].slots[s].st = "E"

Propose(r, s) ==
  LET b == node[r].bal + 1
      m == [t |-> "A", r |-> r, s |-> s, b |-> b]
  IN  /\ node[r].slots[s].st = "E"
      /\ b <= 2
      /\ node' = [node EXCEPT ![r].bal = b,
                              ![r].slots[s].st = "A",
                              ![r].slots[s].vote.b = b,
                              ![r].slots[s].vote.v = r]
      /\ msgs' = msgs \cup {[t |-> "A", r |-> r, s |-> s, b |-> node'[r].bal]}
      /\ req' = <<r, s>>
      /\ UNCHANGED log

Commit(s) ==
  LET hits == {m \in msgs : m.t = "A" /\ m.s = s}
  IN  /\ Cardinality(hits) >= 2
      /\ [s |-> s] \notin Range(log)
      /\ log' = Append(log, [s |-> s])
      /\ UNCHANGED <<node, msgs, req>>

Next == (\E r \in Node, s \in Slot : Propose(r, s)) \/ (\E s \in Slot : Commit(s))
====
