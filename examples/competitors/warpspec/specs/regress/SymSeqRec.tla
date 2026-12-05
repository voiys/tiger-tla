---- MODULE SymSeqRec ----
\* SYMMETRY over a sequence of records holding model values, beside a function of the
\* same values: the log's records are remapped in place and the counter moves with them
EXTENDS Naturals, Sequences, TLC
CONSTANTS a, b, c
Procs == {a, b, c}
VARIABLES log, cnt
TypeOK == /\ log \in Seq([who : Procs, n : 0..1])
          /\ Len(log) <= 3
          /\ cnt \in [Procs -> 0..1]
Init == log = <<>> /\ cnt = [p \in Procs |-> 0]
Put(p) == /\ Len(log) < 3
          /\ log' = Append(log, [who |-> p, n |-> cnt[p]])
          /\ cnt' = [cnt EXCEPT ![p] = 1 - @]
Take == /\ log # <<>>
        /\ log' = Tail(log)
        /\ UNCHANGED cnt
Next == Take \/ \E p \in Procs : Put(p)
Perms == Permutations(Procs)
====
