---- MODULE TraceActionNames ----
\* A counterexample's steps are named for the bare operator TLC splits Next at, as TLC 1.7
\* prints `<Send line ...>`, whether the call's arguments are constants or a family slot
\* walks them at run time
EXTENDS Naturals
CONSTANTS Procs
VARIABLES sent, n
Init == sent = [p \in Procs |-> 0] /\ n = 0
Send(p, k) == /\ sent[p] < 2
              /\ sent' = [sent EXCEPT ![p] = @ + k]
              /\ n' = n
Bump(m) == n' = n + m /\ UNCHANGED sent
Next == \/ \E p \in Procs : Send(p, 1)
        \/ \E m \in n..(n + 9) : m > n + 8 /\ Bump(m - n)
Safe == ~(n = 9 /\ \E p \in Procs : sent[p] = 1)
====
