---- MODULE UfsccStack ----
\* Bounded exhaustive TLA+ model of concurrent UFSCC per-worker DFS stacks
\* (src/liveness_ufscc.zig: unwind_dead, trim_r_to_max, finish_frame,
\* collapse_r_to, pick_from_list) over a 4-node DAG + overlapping child SCC:
\*   1 <-> 1 (accepting parent SCC), 1 -> 2, 2 <-> 3 (child cycle), 3 -> 4 (tail).
\* Complements Ufscc.tla (which models the union-find lock ring and splice).
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Workers,        \* {1, 2}
    Nodes,          \* {1, 2, 3, 4}
    Accepting,      \* {1}
    UnwindRBeforeS, \* FALSE in prod; TRUE pops dead r_stack before s_stack (m5)
    SingleRPop      \* FALSE in prod; TRUE skips dup-root drain + single pop on .dead (m6)

ASSUME
    /\ Cardinality(Workers) >= 2
    /\ Nodes = {1, 2, 3, 4}
    /\ Accepting \subseteq Nodes
    /\ UnwindRBeforeS \in BOOLEAN
    /\ SingleRPop \in BOOLEAN

Edges == {<<1, 1>>, <<1, 2>>, <<2, 3>>, <<3, 2>>, <<3, 4>>}

Min2(a, b) == IF a <= b THEN a ELSE b
Max2(a, b) == IF a >= b THEN a ELSE b

SameScc(a, b) == a = b \/ {a, b} = {2, 3}

SeqToSet(s) == {s[i] : i \in 1..Len(s)}
PopSeq(s) == SubSeq(s, 1, Len(s) - 1)

RECURSIVE TrimR(_, _, _, _, _)
TrimR(rs, dmap, max_d, par, st) ==
    IF rs = <<>> THEN <<>>
    ELSE LET rt == rs[Len(rs)]
             p1 == par[rt]
             p2 == par[p1]
             p3 == par[p2]
         IN IF dmap[rt] > max_d \/ st[p3] = "dead"
            THEN TrimR(PopSeq(rs), dmap, max_d, par, st)
            ELSE rs

RECURSIVE TrimRDead(_, _, _)
TrimRDead(rs, par, st) ==
    IF rs = <<>> THEN <<>>
    ELSE LET rt == rs[Len(rs)]
             p1 == par[rt]
             p2 == par[p1]
             p3 == par[p2]
         IN IF st[p3] = "dead"
            THEN TrimRDead(PopSeq(rs), par, st)
            ELSE rs

RECURSIVE CollapseR(_, _, _)
CollapseR(rs, dmap, target_d) ==
    IF rs = <<>> THEN <<>>
    ELSE IF dmap[rs[Len(rs)]] > target_d
         THEN CollapseR(PopSeq(rs), dmap, target_d)
         ELSE rs

VARIABLES
    parent,     \* [n \in Nodes -> Nodes]
    state,      \* [n \in Nodes -> {"unvisited", "live", "dead"}]
    has_edge,   \* [n \in Nodes -> BOOLEAN]
    pc,         \* [w \in Workers -> "dfs"|"uw_s"|"uw_r"|"ff_pick"|"done"]
    s_stack,    \* [w \in Workers -> Seq(Nodes)]
    r_stack,    \* [w \in Workers -> Seq(Nodes)]
    disc,       \* [w \in Workers -> [n \in Nodes -> 0..4]]
    next_disc,  \* [w \in Workers -> 1..5]
    done_set,   \* [w \in Workers -> SUBSET Nodes]
    uw_max,     \* [w \in Workers -> 0..4]
    ff_u,       \* [w \in Workers -> Nodes]
    ff_rt,      \* [w \in Workers -> Nodes]
    found_acc   \* BOOLEAN

vars == <<parent, state, has_edge, pc, s_stack, r_stack, disc, next_disc,
          done_set, uw_max, ff_u, ff_rt, found_acc>>

Find(x) ==
    LET p1 == parent[x]
        p2 == parent[p1]
        p3 == parent[p2]
    IN p3

RingOf(r) == {n \in Nodes : Find(n) = r}

MaxDisc(w, ss) == IF ss = <<>> THEN 0 ELSE disc[w][ss[Len(ss)]]

MinDisc(S) == CHOOSE d \in S : \A e \in S : d <= e

Init ==
    /\ parent = [n \in Nodes |-> n]
    /\ state = [n \in Nodes |-> "unvisited"]
    /\ has_edge = [n \in Nodes |-> FALSE]
    /\ pc = [w \in Workers |-> "dfs"]
    /\ s_stack = [w \in Workers |-> <<>>]
    /\ r_stack = [w \in Workers |-> <<>>]
    /\ disc = [w \in Workers |-> [n \in Nodes |-> 0]]
    /\ next_disc = [w \in Workers |-> 1]
    /\ done_set = [w \in Workers |-> {}]
    /\ uw_max = [w \in Workers |-> 0]
    /\ ff_u = [w \in Workers |-> 1]
    /\ ff_rt = [w \in Workers |-> 1]
    /\ found_acc = FALSE

StartRoot(w, u) ==
    /\ pc[w] = "dfs"
    /\ s_stack[w] = <<>>
    /\ r_stack[w] = <<>>
    /\ ~found_acc
    /\ u \notin done_set[w]
    /\ state[Find(u)] # "dead"
    /\ next_disc[w] <= 4
    /\ state' = IF state[u] = "unvisited"
                THEN [state EXCEPT ![u] = "live"] ELSE state
    /\ s_stack' = [s_stack EXCEPT ![w] = <<u>>]
    /\ r_stack' = [r_stack EXCEPT ![w] = <<u>>]
    /\ disc' = [disc EXCEPT ![w][u] = next_disc[w]]
    /\ next_disc' = [next_disc EXCEPT ![w] = @ + 1]
    /\ UNCHANGED <<parent, has_edge, pc, done_set, uw_max, ff_u, ff_rt, found_acc>>

PushEdge(w, v) ==
    /\ pc[w] = "dfs"
    /\ s_stack[w] # <<>>
    /\ ~found_acc
    /\ LET u == s_stack[w][Len(s_stack[w])]
           ru == Find(u)
           rv == Find(v)
       IN /\ <<u, v>> \in Edges
          /\ state[ru] # "dead"
          /\ state[rv] # "dead"
          /\ v \notin SeqToSet(s_stack[w])
          /\ v \notin done_set[w]
          /\ next_disc[w] <= 4
          /\ state' = IF state[v] = "unvisited"
                      THEN [state EXCEPT ![v] = "live"] ELSE state
          /\ has_edge' = IF rv = ru THEN [has_edge EXCEPT ![ru] = TRUE] ELSE has_edge
          /\ s_stack' = [s_stack EXCEPT ![w] = Append(@, v)]
          /\ r_stack' = IF rv # ru
                        THEN [r_stack EXCEPT ![w] = Append(@, v)] ELSE r_stack
          /\ disc' = [disc EXCEPT ![w][v] = next_disc[w]]
          /\ next_disc' = [next_disc EXCEPT ![w] = @ + 1]
    /\ UNCHANGED <<parent, pc, done_set, uw_max, ff_u, ff_rt, found_acc>>

BackEdge(w, v) ==
    /\ pc[w] = "dfs"
    /\ s_stack[w] # <<>>
    /\ ~found_acc
    /\ LET u == s_stack[w][Len(s_stack[w])]
           ru == Find(u)
           rv == Find(v)
           lo == Min2(ru, rv)
           hi == Max2(ru, rv)
       IN /\ <<u, v>> \in Edges
          /\ state[ru] # "dead"
          /\ state[rv] # "dead"
          /\ v \in SeqToSet(s_stack[w])
          /\ (v = u \/ ru # rv)
          /\ has_edge' = [has_edge EXCEPT ![lo] = TRUE]
          /\ parent' = IF ru # rv THEN [parent EXCEPT ![hi] = lo] ELSE parent
          /\ r_stack' = [r_stack EXCEPT ![w] = CollapseR(@, disc[w], disc[w][v])]
    /\ UNCHANGED <<state, pc, s_stack, disc, next_disc, done_set, uw_max, ff_u, ff_rt, found_acc>>

DoneEdge(w, v) ==
    /\ pc[w] = "dfs"
    /\ s_stack[w] # <<>>
    /\ ~found_acc
    /\ LET u == s_stack[w][Len(s_stack[w])]
           ru == Find(u)
           rv == Find(v)
           lo == Min2(ru, rv)
           hi == Max2(ru, rv)
           ring == RingOf(ru) \cup RingOf(rv)
           on_s == ring \cap SeqToSet(s_stack[w])
       IN /\ <<u, v>> \in Edges
          /\ state[ru] # "dead"
          /\ state[rv] # "dead"
          /\ v \notin SeqToSet(s_stack[w])
          /\ v \in done_set[w]
          /\ ru # rv
          /\ parent' = [parent EXCEPT ![hi] = lo]
          /\ has_edge' = [has_edge EXCEPT ![lo] = TRUE]
          /\ IF on_s = {}
             THEN /\ pc' = [pc EXCEPT ![w] = IF UnwindRBeforeS THEN "uw_r" ELSE "uw_s"]
                  /\ UNCHANGED r_stack
             ELSE /\ r_stack' = [r_stack EXCEPT ![w] =
                      CollapseR(@, disc[w], MinDisc({disc[w][x] : x \in on_s}))]
                  /\ UNCHANGED pc
    /\ UNCHANGED <<state, s_stack, disc, next_disc, done_set, uw_max, ff_u, ff_rt, found_acc>>

ObserveDeadTop(w) ==
    /\ pc[w] = "dfs"
    /\ s_stack[w] # <<>>
    /\ ~found_acc
    /\ state[Find(s_stack[w][Len(s_stack[w])])] = "dead"
    /\ pc' = [pc EXCEPT ![w] = IF UnwindRBeforeS THEN "uw_r" ELSE "uw_s"]
    /\ UNCHANGED <<parent, state, has_edge, s_stack, r_stack, disc, next_disc,
                   done_set, uw_max, ff_u, ff_rt, found_acc>>

UnwindS(w) ==
    /\ pc[w] = "uw_s"
    /\ IF s_stack[w] # <<>> /\ state[Find(s_stack[w][Len(s_stack[w])])] = "dead"
       THEN LET top == s_stack[w][Len(s_stack[w])] IN
            /\ s_stack' = [s_stack EXCEPT ![w] = PopSeq(@)]
            /\ done_set' = [done_set EXCEPT ![w] = @ \cup {top}]
            /\ UNCHANGED <<pc, uw_max>>
       ELSE /\ uw_max' = [uw_max EXCEPT ![w] = MaxDisc(w, s_stack[w])]
            /\ pc' = [pc EXCEPT ![w] = IF UnwindRBeforeS THEN "dfs" ELSE "uw_r"]
            /\ UNCHANGED <<s_stack, done_set>>
    /\ UNCHANGED <<parent, state, has_edge, r_stack, disc, next_disc, ff_u, ff_rt, found_acc>>

UnwindR(w) ==
    /\ pc[w] = "uw_r"
    /\ IF UnwindRBeforeS
       THEN /\ r_stack' = [r_stack EXCEPT ![w] = TrimRDead(@, parent, state)]
            /\ pc' = [pc EXCEPT ![w] = "uw_s"]
       ELSE /\ r_stack' = [r_stack EXCEPT ![w] = TrimR(@, disc[w], uw_max[w], parent, state)]
            /\ pc' = [pc EXCEPT ![w] = "dfs"]
    /\ UNCHANGED <<parent, state, has_edge, s_stack, disc, next_disc,
                   done_set, uw_max, ff_u, ff_rt, found_acc>>

FinishFrame(w) ==
    /\ pc[w] = "dfs"
    /\ s_stack[w] # <<>>
    /\ ~found_acc
    /\ LET u == s_stack[w][Len(s_stack[w])]
           ru == Find(u)
           rest == PopSeq(s_stack[w])
       IN /\ state[ru] # "dead"
          /\ \A v \in Nodes : <<u, v>> \in Edges =>
                (v \in done_set[w] \/ state[Find(v)] = "dead"
                 \/ (v # u /\ Find(v) = ru) \/ (v = u /\ has_edge[ru]))
          /\ s_stack' = [s_stack EXCEPT ![w] = rest]
          /\ done_set' = [done_set EXCEPT ![w] = @ \cup {u}]
          /\ LET r_trim == TrimR(r_stack[w], disc[w], disc[w][u], parent, state)
                 max_d == MaxDisc(w, rest)
             IN IF rest # <<>> /\ Find(rest[Len(rest)]) = ru
                THEN /\ r_stack' = [r_stack EXCEPT ![w] =
                          IF SingleRPop THEN r_stack[w]
                          ELSE TrimR(r_trim, disc[w], max_d, parent, state)]
                     /\ UNCHANGED <<pc, ff_u, ff_rt>>
                ELSE IF r_trim = <<>>
                THEN /\ r_stack' = [r_stack EXCEPT ![w] = <<>>]
                     /\ UNCHANGED <<pc, ff_u, ff_rt>>
                ELSE LET rt == r_trim[Len(r_trim)]
                         rt_r == Find(rt)
                     IN IF state[rt_r] = "dead"
                        THEN /\ r_stack' = [r_stack EXCEPT ![w] = r_trim]
                             /\ pc' = [pc EXCEPT ![w] = IF UnwindRBeforeS THEN "uw_r" ELSE "uw_s"]
                             /\ UNCHANGED <<ff_u, ff_rt>>
                        ELSE IF rest # <<>> /\ Find(rest[Len(rest)]) = rt_r
                        THEN /\ r_stack' = [r_stack EXCEPT ![w] =
                                  IF SingleRPop THEN r_trim
                                  ELSE TrimR(r_trim, disc[w], max_d, parent, state)]
                             /\ UNCHANGED <<pc, ff_u, ff_rt>>
                        ELSE IF disc[w][rt] <= max_d /\ ru # rt_r
                        THEN /\ r_stack' = [r_stack EXCEPT ![w] = r_trim]
                             /\ UNCHANGED <<pc, ff_u, ff_rt>>
                        ELSE /\ r_stack' = [r_stack EXCEPT ![w] = r_trim]
                             /\ pc' = [pc EXCEPT ![w] = "ff_pick"]
                             /\ ff_u' = [ff_u EXCEPT ![w] = u]
                             /\ ff_rt' = [ff_rt EXCEPT ![w] = rt]
    /\ UNCHANGED <<parent, state, has_edge, disc, next_disc, uw_max, found_acc>>

FinishPickDead(w) ==
    /\ pc[w] = "ff_pick"
    /\ (found_acc \/ state[Find(ff_rt[w])] = "dead")
    /\ IF SingleRPop
       THEN /\ r_stack' = [r_stack EXCEPT ![w] = IF @ = <<>> THEN <<>> ELSE PopSeq(@)]
            /\ pc' = [pc EXCEPT ![w] = "dfs"]
       ELSE /\ pc' = [pc EXCEPT ![w] = IF UnwindRBeforeS THEN "uw_r" ELSE "uw_s"]
            /\ UNCHANGED r_stack
    /\ UNCHANGED <<parent, state, has_edge, s_stack, disc, next_disc,
                   done_set, uw_max, ff_u, ff_rt, found_acc>>

FinishPickCollapse(w) ==
    /\ pc[w] = "ff_pick"
    /\ ~found_acc
    /\ LET r == Find(ff_rt[w])
           on_s == RingOf(r) \cap SeqToSet(s_stack[w])
       IN /\ state[r] # "dead"
          /\ on_s # {}
          /\ r_stack' = [r_stack EXCEPT ![w] =
                 CollapseR(@, disc[w], MinDisc({disc[w][x] : x \in on_s}))]
          /\ pc' = [pc EXCEPT ![w] = IF SingleRPop THEN "dfs"
                    ELSE IF UnwindRBeforeS THEN "uw_r" ELSE "uw_s"]
    /\ UNCHANGED <<parent, state, has_edge, s_stack, disc, next_disc,
                   done_set, uw_max, ff_u, ff_rt, found_acc>>

FinishPickMember(w, m) ==
    /\ pc[w] = "ff_pick"
    /\ ~found_acc
    /\ LET r == Find(ff_rt[w])
           ring == RingOf(r)
       IN /\ state[r] # "dead"
          /\ ring \cap SeqToSet(s_stack[w]) = {}
          /\ m \in ring
          /\ m \notin done_set[w]
          /\ next_disc[w] <= 4
          /\ s_stack' = [s_stack EXCEPT ![w] = Append(@, m)]
          /\ disc' = [disc EXCEPT ![w][m] = next_disc[w]]
          /\ next_disc' = [next_disc EXCEPT ![w] = @ + 1]
          /\ pc' = [pc EXCEPT ![w] = "dfs"]
    /\ UNCHANGED <<parent, state, has_edge, r_stack, done_set, uw_max, ff_u, ff_rt, found_acc>>

FinishPickClose(w) ==
    /\ pc[w] = "ff_pick"
    /\ ~found_acc
    /\ LET r == Find(ff_rt[w])
           ring == RingOf(r)
           non_triv == Cardinality(ring) > 1 \/ has_edge[r]
           acc == non_triv /\ (\E x \in ring : x \in Accepting)
       IN /\ state[r] # "dead"
          /\ ring \subseteq done_set[w]
          /\ found_acc' = (found_acc \/ acc)
          /\ state' = [n \in Nodes |-> IF n \in ring THEN "dead" ELSE state[n]]
          /\ IF SingleRPop
             THEN /\ r_stack' = [r_stack EXCEPT ![w] = IF @ = <<>> THEN <<>> ELSE PopSeq(@)]
                  /\ pc' = [pc EXCEPT ![w] = "dfs"]
             ELSE /\ pc' = [pc EXCEPT ![w] = IF UnwindRBeforeS THEN "uw_r" ELSE "uw_s"]
                  /\ UNCHANGED r_stack
    /\ UNCHANGED <<parent, has_edge, s_stack, disc, next_disc, done_set, uw_max, ff_u, ff_rt>>

Finish(w) ==
    /\ pc[w] = "dfs"
    /\ (found_acc \/ (s_stack[w] = <<>> /\ r_stack[w] = <<>> /\ \A n \in Nodes : state[n] = "dead"))
    /\ pc' = [pc EXCEPT ![w] = "done"]
    /\ UNCHANGED <<parent, state, has_edge, s_stack, r_stack, disc, next_disc,
                   done_set, uw_max, ff_u, ff_rt, found_acc>>

Terminating ==
    /\ \A w \in Workers : pc[w] = "done"
    /\ UNCHANGED vars

Next ==
    \/ (\E w \in Workers :
          \/ (\E u \in Nodes : StartRoot(w, u) \/ PushEdge(w, u) \/ BackEdge(w, u)
                               \/ DoneEdge(w, u) \/ FinishPickMember(w, u))
          \/ ObserveDeadTop(w)
          \/ UnwindS(w)
          \/ UnwindR(w)
          \/ FinishFrame(w)
          \/ FinishPickDead(w)
          \/ FinishPickCollapse(w)
          \/ FinishPickClose(w)
          \/ Finish(w))
    \/ Terminating

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ parent \in [Nodes -> Nodes]
    /\ state \in [Nodes -> {"unvisited", "live", "dead"}]
    /\ has_edge \in [Nodes -> BOOLEAN]
    /\ pc \in [Workers -> {"dfs", "uw_s", "uw_r", "ff_pick", "done"}]
    /\ next_disc \in [Workers -> 1..5]
    /\ found_acc \in BOOLEAN

StackDiscAligned ==
    \A w \in Workers :
        pc[w] = "dfs" =>
            /\ (s_stack[w] = <<>> => r_stack[w] = <<>>)
            /\ (r_stack[w] # <<>> =>
                  disc[w][r_stack[w][Len(r_stack[w])]] <= disc[w][s_stack[w][Len(s_stack[w])]])

NoFakeUnion ==
    \A n \in Nodes : SameScc(n, parent[n])

CompleteAtDone ==
    (\A w \in Workers : pc[w] = "done") =>
        (found_acc /\ \A n \in Nodes : state[n] = "dead")
====
