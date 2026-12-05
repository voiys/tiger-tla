---- MODULE EnumSelect ----
EXTENDS Naturals, Sequences
CONSTANT Procs, None
VARIABLE q, owner, seen, c
NotFirst(p) == p # Head(q)
Init == /\ q = <<>>
        /\ owner = None
        /\ seen = {}
        /\ c = 0
Next == /\ c < 4
        /\ c' = c + 1
        /\ \/ \E p \in Procs :
                /\ q' = Append(q, p)
                /\ owner' = IF owner = None THEN p ELSE owner
                /\ seen' = seen \cup {p}
           \/ /\ q # <<>>
              /\ q' = SelectSeq(q, NotFirst)
              /\ owner' = IF Len(q') = 0 THEN None ELSE q'[1]
              /\ UNCHANGED seen
Inv == /\ owner \in Procs \cup {None}
       /\ \A i \in 1..Len(q) : q[i] \in seen
====
