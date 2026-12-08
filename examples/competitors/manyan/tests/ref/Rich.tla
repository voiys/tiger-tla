---- MODULE Rich ----
\* Values as TLC prints them: model values, records, functions, sequences, strings.
EXTENDS Naturals, Sequences
CONSTANT Procs
VARIABLES pc, log, f
Init == /\ pc = [p \in Procs |-> "idle"]
        /\ log = <<>>
        /\ f = [n \in {1, 2} |-> {}]
Next == \E p \in Procs :
          /\ pc[p] = "idle"
          /\ pc' = [pc EXCEPT ![p] = "done"]
          /\ log' = Append(log, [who |-> p, at |-> Len(log)])
          /\ f' = [f EXCEPT ![1] = @ \cup {p}]
NotAllDone == \E p \in Procs : pc[p] # "done"
====
