---- MODULE Ufscc ----
\* Bounded exhaustive TLA+ model of concurrent Bloemen-Laarman-van de Pol UFSCC
\* (src/liveness_ufscc.zig & src/liveness_ufscc_shared.zig):
\*   - Union-find parent array (parent[n] <= n always, acyclic by construction)
\*   - Cyclic singly-linked list_next rings with claim bit (`list_lock`)
\*   - Canonical min(ra, rb) -> max(ra, rb) claim ordering (deadlock-free)
\*   - Node lifecycle: unvisited -> live -> dead (immutable once dead)
\*   - Acceptance gated on non-trivial SCC (>= 2 nodes or self-loop in Edges)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Workers,            \* {1, 2}
    Nodes,              \* {1, 2, 3, 4}
    Accepting,          \* subset of Nodes marking accepting witness states
    OrderedLocks,       \* TRUE in prod; FALSE drops min/max order (m1 deadlock)
    ParentBeforeSplice, \* FALSE in prod; TRUE writes parent before splice (m2)
    DeadWithoutLock,    \* FALSE in prod; TRUE skips list_lock in MarkDead (m3)
    AcceptSingleNoEdge  \* FALSE in prod; TRUE accepts singleton w/o edge (m4)

ASSUME
    /\ Cardinality(Workers) >= 2
    /\ Nodes = {1, 2, 3, 4}
    /\ Accepting \subseteq Nodes
    /\ OrderedLocks \in BOOLEAN
    /\ ParentBeforeSplice \in BOOLEAN
    /\ DeadWithoutLock \in BOOLEAN
    /\ AcceptSingleNoEdge \in BOOLEAN

\* Overlapping cycles {1,2,3} plus tail edge 3->4 (singleton 4 has no self-loop).
Edges == {<<1, 2>>, <<2, 1>>, <<2, 3>>, <<3, 2>>, <<3, 4>>}

Min2(a, b) == IF a <= b THEN a ELSE b
Max2(a, b) == IF a >= b THEN a ELSE b

VARIABLES
    parent,       \* [n \in Nodes -> Nodes]
    list_next,    \* [n \in Nodes -> Nodes]
    list_lock,    \* [n \in Nodes -> {0} \cup Workers]
    state,        \* [n \in Nodes -> {"unvisited", "live", "dead"}]
    has_edge,     \* [n \in Nodes -> BOOLEAN]
    w_pc,         \* [w \in Workers -> "idle"|"u_hi"|"u_splice"|"u_parent"|"u_unlock"|"md_commit"|"done"]
    w_a,          \* [w \in Workers -> Nodes]
    w_b,          \* [w \in Workers -> Nodes]
    w_lo,         \* [w \in Workers -> Nodes]
    w_hi,         \* [w \in Workers -> Nodes]
    w_done,       \* [w \in Workers -> SUBSET Nodes]
    w_root,       \* [w \in Workers -> Nodes]
    w_members,    \* [w \in Workers -> SUBSET Nodes]
    found_acc,    \* BOOLEAN
    acc_members,  \* SUBSET Nodes (ghost witness for SoundAcceptance)
    bad_dead_u    \* BOOLEAN (ghost latch if Unite ever merges a dead root)

vars == <<parent, list_next, list_lock, state, has_edge,
          w_pc, w_a, w_b, w_lo, w_hi, w_done, w_root, w_members,
          found_acc, acc_members, bad_dead_u>>

\* Bounded Find (|Nodes| = 4 so max chain length is 3).
Find(x) ==
    LET p1 == parent[x]
        p2 == parent[p1]
        p3 == parent[p2]
    IN p3

\* Bounded cyclic ring membership (|Nodes| = 4).
RingOf(x) ==
    LET n1 == list_next[x]
        n2 == list_next[n1]
        n3 == list_next[n2]
    IN {x, n1, n2, n3}

SameList(a, b) == b \in RingOf(a)

NonTrivialScc(S) ==
    Cardinality(S) > 1 \/ (\E x \in S : <<x, x>> \in Edges)

IsClosedScc(S) ==
    \A u \in S : \A v \in Nodes :
        (<<u, v>> \in Edges /\ v \notin S) => state[v] = "dead"

IsAcceptingScc(S) ==
    NonTrivialScc(S) /\ (\E x \in S : x \in Accepting)

\* A true maximal reachable non-trivial accepting SCC in Edges: {1,2,3} if it meets Accepting.
HasTrueAccepting ==
    (\E x \in {1, 2, 3} : x \in Accepting)

Init ==
    /\ parent = [n \in Nodes |-> n]
    /\ list_next = [n \in Nodes |-> n]
    /\ list_lock = [n \in Nodes |-> 0]
    /\ state = [n \in Nodes |-> "unvisited"]
    /\ has_edge = [n \in Nodes |-> FALSE]
    /\ w_pc = [w \in Workers |-> "idle"]
    /\ w_a = [w \in Workers |-> 1]
    /\ w_b = [w \in Workers |-> 1]
    /\ w_lo = [w \in Workers |-> 1]
    /\ w_hi = [w \in Workers |-> 1]
    /\ w_done = [w \in Workers |-> {}]
    /\ w_root = [w \in Workers |-> 1]
    /\ w_members = [w \in Workers |-> {}]
    /\ found_acc = FALSE
    /\ acc_members = {}
    /\ bad_dead_u = FALSE

\* Worker claims an unvisited node as live (or records self-loop if present).
MarkLive(w, u) ==
    /\ w_pc[w] = "idle"
    /\ state[u] = "unvisited"
    /\ state' = [state EXCEPT ![u] = "live"]
    /\ has_edge' = [has_edge EXCEPT ![u] = @ \/ (<<u, u>> \in Edges)]
    /\ UNCHANGED <<parent, list_next, list_lock, w_pc, w_a, w_b, w_lo, w_hi,
                   w_done, w_root, w_members, found_acc, acc_members, bad_dead_u>>

\* Worker finishes exploring all outgoing edges of live node u (once all out-neighbors are done/dead).
ExploreLocal(w, u) ==
    /\ w_pc[w] = "idle"
    /\ state[u] = "live"
    /\ u \notin w_done[w]
    /\ \A v \in Nodes : <<u, v>> \in Edges =>
          (v \in w_done[w] \/ state[v] = "dead" \/ SameList(u, v))
    /\ w_done' = [w_done EXCEPT ![w] = @ \cup {u}]
    /\ UNCHANGED <<parent, list_next, list_lock, state, has_edge, w_pc, w_a, w_b, w_lo, w_hi,
                   w_root, w_members, found_acc, acc_members, bad_dead_u>>

\* Step 1 of Unite(a, b) along a live cyclic edge (both endpoints share the {1,2,3} SCC).
UniteStart(w, a, b) ==
    LET ra == Find(a)
        rb == Find(b)
        fst == IF OrderedLocks THEN Min2(ra, rb) ELSE ra
        snd == IF OrderedLocks THEN Max2(ra, rb) ELSE rb
    IN
    /\ w_pc[w] = "idle"
    /\ <<a, b>> \in Edges
    /\ state[a] = "live"
    /\ state[b] = "live"
    /\ <<b, a>> \in Edges
    /\ ra # rb
    /\ state[ra] = "live"
    /\ state[rb] = "live"
    /\ list_lock[fst] = 0
    /\ list_lock' = [list_lock EXCEPT ![fst] = w]
    /\ w_pc' = [w_pc EXCEPT ![w] = "u_hi"]
    /\ w_a' = [w_a EXCEPT ![w] = a]
    /\ w_b' = [w_b EXCEPT ![w] = b]
    /\ w_lo' = [w_lo EXCEPT ![w] = fst]
    /\ w_hi' = [w_hi EXCEPT ![w] = snd]
    /\ UNCHANGED <<parent, list_next, state, has_edge, w_done, w_root, w_members,
                   found_acc, acc_members, bad_dead_u>>

\* Step 2 of Unite: acquire second root lock (deadlocks when OrderedLocks = FALSE!).
UniteAcquireHi(w) ==
    /\ w_pc[w] = "u_hi"
    /\ list_lock[w_hi[w]] = 0
    /\ list_lock' = [list_lock EXCEPT ![w_hi[w]] = w]
    /\ w_pc' = [w_pc EXCEPT ![w] = IF ParentBeforeSplice THEN "u_parent" ELSE "u_splice"]
    /\ UNCHANGED <<parent, list_next, state, has_edge, w_a, w_b, w_lo, w_hi,
                   w_done, w_root, w_members, found_acc, acc_members, bad_dead_u>>

\* Abort Unite if either claimed node stopped being a live root before acquiring second lock.
UniteAbortHi(w) ==
    /\ w_pc[w] = "u_hi"
    /\ (Find(w_lo[w]) # w_lo[w] \/ state[w_lo[w]] # "live"
        \/ Find(w_hi[w]) # w_hi[w] \/ state[w_hi[w]] # "live")
    /\ list_lock' = [list_lock EXCEPT ![w_lo[w]] = 0]
    /\ w_pc' = [w_pc EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<parent, list_next, state, has_edge, w_a, w_b, w_lo, w_hi,
                   w_done, w_root, w_members, found_acc, acc_members, bad_dead_u>>

\* Step 3 of Unite: splice circular list_next rings atomically while holding both locks.
UniteSplice(w) ==
    LET lo == w_lo[w]
        hi == w_hi[w]
        ln == list_next[lo]
        hn == list_next[hi]
    IN
    /\ w_pc[w] = "u_splice"
    /\ IF Find(lo) = lo /\ Find(hi) = hi /\ state[lo] = "live" /\ state[hi] = "live"
       THEN /\ list_next' = [list_next EXCEPT ![hi] = ln, ![lo] = hn]
            /\ w_pc' = [w_pc EXCEPT ![w] = IF ParentBeforeSplice THEN "u_unlock" ELSE "u_parent"]
            /\ UNCHANGED bad_dead_u
       ELSE /\ bad_dead_u' = (bad_dead_u \/ state[lo] = "dead" \/ state[hi] = "dead")
            /\ w_pc' = [w_pc EXCEPT ![w] = "u_unlock"]
            /\ UNCHANGED list_next
    /\ UNCHANGED <<parent, list_lock, state, has_edge, w_a, w_b, w_lo, w_hi,
                   w_done, w_root, w_members, found_acc, acc_members>>

\* Step 4 of Unite: publish parent[hi] := lo (smaller id wins so parent stays acyclic).
UniteParent(w) ==
    LET lo == Min2(w_lo[w], w_hi[w])
        hi == Max2(w_lo[w], w_hi[w])
    IN
    /\ w_pc[w] = "u_parent"
    /\ bad_dead_u' = (bad_dead_u \/ state[lo] = "dead" \/ state[hi] = "dead")
    /\ parent' = [parent EXCEPT ![hi] = lo]
    /\ has_edge' = [has_edge EXCEPT ![lo] = TRUE]
    /\ w_pc' = [w_pc EXCEPT ![w] = IF ParentBeforeSplice THEN "u_splice" ELSE "u_unlock"]
    /\ UNCHANGED <<list_next, list_lock, state, w_a, w_b, w_lo, w_hi,
                   w_done, w_root, w_members, found_acc, acc_members>>

\* Step 5 of Unite: release both locks.
UniteUnlock(w) ==
    /\ w_pc[w] = "u_unlock"
    /\ list_lock' = [list_lock EXCEPT ![w_lo[w]] = 0, ![w_hi[w]] = 0]
    /\ w_pc' = [w_pc EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<parent, list_next, state, has_edge, w_a, w_b, w_lo, w_hi,
                   w_done, w_root, w_members, found_acc, acc_members, bad_dead_u>>

\* Step 1 of MarkDead: acquire root claim bit (skipped in mutant m3 DeadWithoutLock = TRUE).
MarkDeadStart(w, r) ==
    /\ w_pc[w] = "idle"
    /\ state[r] = "live"
    /\ Find(r) = r
    /\ (DeadWithoutLock \/ list_lock[r] = 0)
    /\ LET ring == RingOf(r) IN
       /\ ring \subseteq w_done[w]
       /\ IsClosedScc(ring)
       /\ list_lock' = IF DeadWithoutLock THEN list_lock ELSE [list_lock EXCEPT ![r] = w]
       /\ w_root' = [w_root EXCEPT ![w] = r]
       /\ w_members' = [w_members EXCEPT ![w] = ring]
       /\ w_pc' = [w_pc EXCEPT ![w] = "md_commit"]
    /\ UNCHANGED <<parent, list_next, state, has_edge, w_a, w_b, w_lo, w_hi,
                   w_done, found_acc, acc_members, bad_dead_u>>

\* Step 2 of MarkDead: check acceptance, mark all members dead, release claim bit.
MarkDeadCommit(w) ==
    LET r == w_root[w]
        S == w_members[w]
        non_triv == (Cardinality(S) > 1) \/ has_edge[r]
        triggers == (AcceptSingleNoEdge \/ non_triv) /\ (\E x \in S : x \in Accepting)
    IN
    /\ w_pc[w] = "md_commit"
    /\ state' = [n \in Nodes |-> IF n \in S THEN "dead" ELSE state[n]]
    /\ list_lock' = IF DeadWithoutLock THEN list_lock ELSE [list_lock EXCEPT ![r] = 0]
    /\ found_acc' = (found_acc \/ triggers)
    /\ acc_members' = IF (~found_acc /\ triggers) THEN S ELSE acc_members
    /\ w_pc' = [w_pc EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<parent, list_next, has_edge, w_a, w_b, w_lo, w_hi,
                   w_done, w_root, w_members, bad_dead_u>>

\* Worker finishes when all nodes are dead (or acceptance already found).
Finish(w) ==
    /\ w_pc[w] = "idle"
    /\ (found_acc \/ (\A n \in Nodes : state[n] = "dead"))
    /\ w_pc' = [w_pc EXCEPT ![w] = "done"]
    /\ UNCHANGED <<parent, list_next, list_lock, state, has_edge, w_a, w_b, w_lo, w_hi,
                   w_done, w_root, w_members, found_acc, acc_members, bad_dead_u>>

Terminating ==
    /\ \A w \in Workers : w_pc[w] = "done"
    /\ UNCHANGED vars

Next ==
    \/ (\E w \in Workers :
          \/ (\E u \in Nodes : MarkLive(w, u) \/ ExploreLocal(w, u) \/ MarkDeadStart(w, u))
          \/ (\E a, b \in Nodes : UniteStart(w, a, b))
          \/ UniteAcquireHi(w)
          \/ UniteAbortHi(w)
          \/ UniteSplice(w)
          \/ UniteParent(w)
          \/ UniteUnlock(w)
          \/ MarkDeadCommit(w)
          \/ Finish(w))
    \/ Terminating

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ parent \in [Nodes -> Nodes]
    /\ list_next \in [Nodes -> Nodes]
    /\ list_lock \in [Nodes -> ({0} \cup Workers)]
    /\ state \in [Nodes -> {"unvisited", "live", "dead"}]
    /\ has_edge \in [Nodes -> BOOLEAN]
    /\ w_pc \in [Workers -> {"idle", "u_hi", "u_splice", "u_parent", "u_unlock",
                             "md_commit", "done"}]
    /\ found_acc \in BOOLEAN
    /\ bad_dead_u \in BOOLEAN

ParentAcyclic ==
    \A n \in Nodes : parent[n] <= n

DeadClosed ==
    \A u, v \in Nodes :
        (state[u] = "dead" /\ <<u, v>> \in Edges /\ state[v] # "dead")
            => ~((u = 1 /\ v \in {2, 3}) \/ (u = 2 /\ v \in {1, 3}) \/ (u = 3 /\ v \in {1, 2}))

DeadNeverUnites ==
    ~bad_dead_u

CycleListConsistent ==
    \A n \in Nodes : parent[n] # n => SameList(n, parent[n])

SoundAcceptance ==
    found_acc =>
        /\ acc_members # {}
        /\ NonTrivialScc(acc_members)
        /\ (\E x \in acc_members : x \in Accepting)

CompleteAtDone ==
    (\A w \in Workers : w_pc[w] = "done") => (HasTrueAccepting => found_acc)
====
