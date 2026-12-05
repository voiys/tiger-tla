---- MODULE SetJoin ----
\* A runtime set joined by \cup or an IF arm to a constant its universe lacks keeps that
\* constant; an application under => is checked only when the antecedent holds; S \ {c}
\* cannot hold c; AreConnectedIn follows TLC's Graphs override
EXTENDS Naturals, Sequences, Graphs
CONSTANTS P1, P2, P3
Procs == {P1, P2, P3}
Edges == {<<P1, P2>>, <<P2, P3>>, <<P3, P1>>}
VARIABLES up, sched
PermSeqs(S) ==
  LET perms[ss \in SUBSET S] ==
        IF ss = {} THEN {<<>>}
        ELSE LET ps == [x \in ss |-> {Append(sq, x) : sq \in perms[ss \ {x}]}]
             IN UNION {ps[x] : x \in ss}
  IN perms[S]
Rng(f) == {f[i] : i \in DOMAIN f}
E == {up[p] : p \in Procs} \ {<<>>}
N == {e[1] : e \in E} \cup {e[2] : e \in E} \cup {P1}
G == [node |-> N, edge |-> E]
TypeOK == /\ up \in [Procs -> Edges \cup {<<>>}]
          /\ \A p \in Procs : up[p] # <<>> => up[p][2] = p
          /\ sched \in Seq(Procs)
Init == up = [p \in Procs |-> <<>>] /\ sched = <<>>
Link(e) == up[e[2]] = <<>> /\ up' = [up EXCEPT ![e[2]] = e] /\ UNCHANGED sched
Cut(p) == up[p] # <<>> /\ up' = [up EXCEPT ![p] = <<>>] /\ UNCHANGED sched
Schedule == LET S == {p \in Procs : up[p] # <<>> /\ p \notin Rng(sched)}
            IN /\ S # {}
               /\ \E sq \in PermSeqs(S) : sched' = sched \o sq
               /\ UNCHANGED up
Pop == sched # <<>> /\ sched' = Tail(sched) /\ UNCHANGED up
Next == (\E e \in Edges : Link(e)) \/ (\E p \in Procs : Cut(p)) \/ Schedule \/ Pop
Root == P1 \in N /\ \A n \in N : AreConnectedIn(n, n, G)
Conn == AreConnectedIn(P1, P3, G) = ({<<P1, P2>>, <<P2, P3>>} \subseteq E)
====
