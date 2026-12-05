---- MODULE SetMapImages ----
\* UNION of a set map whose images are (runtime) sets: the message fan-out idiom
\*   msgs' = msgs \cup UNION { Send(g) : g \in held }
EXTENDS Naturals
Gens == 1..2
VARIABLES held, k, msgs
TypeOK == /\ held \subseteq Gens
          /\ k \in 0..2
          /\ msgs \subseteq [gen : Gens, val : 0..2]
Send(g) == {[gen |-> g, val |-> k]}
Init == held = {} /\ k = 0 /\ msgs = {}
Next == \/ \E g \in Gens : held' = held \cup {g} /\ UNCHANGED << k, msgs >>
        \/ k < 2 /\ k' = k + 1 /\ UNCHANGED << held, msgs >>
        \/ msgs' = msgs \cup UNION { Send(g) : g \in held } /\ UNCHANGED << held, k >>
====
