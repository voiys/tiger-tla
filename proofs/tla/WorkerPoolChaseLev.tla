---- MODULE WorkerPoolChaseLev ----
\* Two-part worker-pool model:
\*   1. GeneralWorkerPool thread_gate + stopping/teardown handshake
\*      (src/general_bfs_pool.zig:127-186)
\*   2. Chase-Lev work-stealing deque with Le et al. (PPoPP 2013) C11 memory-ordering
\*      states (note: general_bfs_pool.zig currently uses SpinBarrier + next_chunk;
\*      this models the Chase-Lev protocol as a reference design for work stealing).
\*
\* Weak-memory modeling for Chase-Lev (owner = 0, thief = 1):
\*   - push(): buf[b] write becomes visible to thieves only after release fence
\*     (tracked via buf_vis / bottom_vis).
\*   - pop(): bottom.store(b-1) followed by seq_cst fence before top.load()
\*     (ensures owner and thief cannot both pass their empty/race check).
\*   - steal(): top.load(acquire), seq_cst fence, bottom.load(acquire), read buf[t],
\*     cmpxchgStrong(top, t, t+1, seq_cst).
EXTENDS Integers, FiniteSets

CONSTANTS
    Tasks,      \* e.g. {1, 2}
    Cap         \* deque circular buffer size (>= Cardinality(Tasks))

ASSUME
    /\ Cardinality(Tasks) >= 1
    /\ Cap >= Cardinality(Tasks)

EmptySlot == 0

VARIABLES
    \* ---- thread_gate & teardown (general_bfs_pool.zig:127-186) ----
    gate,           \* "pending" | "running" | "cancelled"
    stopping,       \* BOOLEAN
    pool_pc,        \* "spawning" | "running" | "stopping" | "joined"
    worker_pc,      \* "wait_gate" | "barrier_wait" | "active" | "exited"
    \* ---- Chase-Lev deque (owner = 0, thief = 1) ----
    top,            \* authoritative top index
    top_hist,       \* modification-order values ever written to top (weak-mem history)
    owner_top_min,  \* owner's coherence lower bound on top (flushed by seq_cst fence)
    bottom,         \* authoritative bottom index
    bottom_vis,     \* thief-visible bottom (lags behind bottom until release/seq_cst)
    buf,            \* [0..(Cap-1) -> Tasks \cup {EmptySlot}]
    buf_vis,        \* thief-visible buffer (lags behind buf until release fence)
    next_push,      \* next task ID to push (1..Cardinality(Tasks)+1)
    owner_pc,       \* "idle" | "push_write" | "push_fence" | "pop_dec" | "pop_fence"
                    \* | "pop_load_top" | "pop_read" | "pop_cas" | "pop_restore"
    owner_b,        \* owner's local bottom value
    owner_t,        \* owner's local top value
    owner_item,     \* owner's read item before commit
    thief_pc,       \* "idle" | "steal_fence" | "steal_load_b" | "steal_read" | "steal_cas"
    thief_t,        \* thief's local top value
    thief_b,        \* thief's local bottom value
    thief_item,     \* thief's read item before CAS
    \* ---- Accounting / oracles ----
    pushed,         \* set of pushed task IDs
    popped,         \* set of task IDs returned by owner pop()
    stolen,         \* set of task IDs returned by thief steal()
    dup_err,        \* TRUE if any task returned more than once
    bad_read_err    \* TRUE if thief read EmptySlot / overwritten garbage

vars == <<gate, stopping, pool_pc, worker_pc,
          top, top_hist, owner_top_min, bottom, bottom_vis, buf, buf_vis, next_push,
          owner_pc, owner_b, owner_t, owner_item,
          thief_pc, thief_t, thief_b, thief_item,
          pushed, popped, stolen, dup_err, bad_read_err>>

MaxTask == Cardinality(Tasks)

Init ==
    /\ gate = "pending"
    /\ stopping = FALSE
    /\ pool_pc = "spawning"
    /\ worker_pc = "wait_gate"
    /\ top = 0
    /\ top_hist = {0}
    /\ owner_top_min = 0
    /\ bottom = 0
    /\ bottom_vis = 0
    /\ buf = [i \in 0..(Cap - 1) |-> EmptySlot]
    /\ buf_vis = [i \in 0..(Cap - 1) |-> EmptySlot]
    /\ next_push = 1
    /\ owner_pc = "idle"
    /\ owner_b = 0
    /\ owner_t = 0
    /\ owner_item = EmptySlot
    /\ thief_pc = "idle"
    /\ thief_t = 0
    /\ thief_b = 0
    /\ thief_item = EmptySlot
    /\ pushed = {}
    /\ popped = {}
    /\ stolen = {}
    /\ dup_err = FALSE
    /\ bad_read_err = FALSE

\* ---- Part 1: thread_gate & teardown ----

\* general_bfs_pool.zig:147: self.thread_gate.store(.running, .release)
GateRun ==
    /\ pool_pc = "spawning"
    /\ gate = "pending"
    /\ gate' = "running"
    /\ pool_pc' = "running"
    /\ UNCHANGED <<stopping, worker_pc, top, top_hist, owner_top_min, bottom, bottom_vis, buf, buf_vis,
                   next_push, owner_pc, owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

\* general_bfs_pool.zig:135: errdefer self.thread_gate.store(.cancelled, .release)
GateCancel ==
    /\ pool_pc = "spawning"
    /\ gate = "pending"
    /\ gate' = "cancelled"
    /\ pool_pc' = "stopping"
    /\ UNCHANGED <<stopping, worker_pc, top, top_hist, owner_top_min, bottom, bottom_vis, buf, buf_vis,
                   next_push, owner_pc, owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

\* general_bfs_pool.zig:179-182: worker spins on gate == .pending, exits if .cancelled
WorkerObserveGate ==
    /\ worker_pc = "wait_gate"
    /\ gate /= "pending"
    /\ worker_pc' = IF gate = "cancelled" THEN "exited" ELSE "barrier_wait"
    /\ UNCHANGED <<gate, stopping, pool_pc, top, top_hist, owner_top_min, bottom, bottom_vis, buf, buf_vis,
                   next_push, owner_pc, owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

\* general_bfs_pool.zig:183-185: start.wait(); if (self.stopping) return;
WorkerStartBarrier ==
    /\ worker_pc = "barrier_wait"
    /\ IF stopping
       THEN worker_pc' = "exited"
       ELSE worker_pc' = "active"
    /\ UNCHANGED <<gate, stopping, pool_pc, top, top_hist, owner_top_min, bottom, bottom_vis, buf, buf_vis,
                   next_push, owner_pc, owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

\* general_bfs_pool.zig:155-157: stop_threads sets stopping = true after active work finishes
PoolStop ==
    /\ pool_pc = "running"
    /\ owner_pc = "idle"
    /\ thief_pc = "idle"
    /\ worker_pc \in {"active", "barrier_wait"}
    /\ stopping' = TRUE
    /\ pool_pc' = "stopping"
    /\ worker_pc' = IF worker_pc = "active" THEN "exited" ELSE worker_pc
    /\ UNCHANGED <<gate, top, top_hist, owner_top_min, bottom, bottom_vis, buf, buf_vis,
                   next_push, owner_pc, owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

PoolJoin ==
    /\ pool_pc = "stopping"
    /\ worker_pc = "exited"
    /\ owner_pc = "idle"
    /\ thief_pc = "idle"
    /\ pool_pc' = "joined"
    /\ UNCHANGED <<gate, stopping, worker_pc, top, top_hist, owner_top_min, bottom, bottom_vis, buf, buf_vis,
                   next_push, owner_pc, owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

\* ---- Part 2: Chase-Lev deque (Le et al., PPoPP 2013) ----
\* Owner may push/pop while pool_pc = "running" (and thief steals while worker_pc = "active").

OwnerPushWrite ==
    /\ pool_pc = "running"
    /\ owner_pc = "idle"
    /\ next_push <= MaxTask
    /\ bottom - top < Cap
    /\ owner_b' = bottom
    /\ buf' = [buf EXCEPT ![bottom % Cap] = next_push]
    \* buf_vis is NOT updated yet until the release fence!
    /\ owner_pc' = "push_fence"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, top, top_hist, owner_top_min, bottom, bottom_vis,
                   buf_vis, next_push, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

\* Release fence makes buf[b] visible, then relaxed store bottom = b + 1
OwnerPushPublish ==
    /\ owner_pc = "push_fence"
    /\ buf_vis' = [buf_vis EXCEPT ![owner_b % Cap] = buf[owner_b % Cap]]
    /\ bottom' = owner_b + 1
    /\ bottom_vis' = owner_b + 1
    /\ pushed' = pushed \cup {next_push}
    /\ next_push' = next_push + 1
    /\ owner_pc' = "idle"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, top, top_hist, owner_top_min, buf,
                   owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   popped, stolen, dup_err, bad_read_err>>

\* pop(): step 1-2: b = bottom - 1; bottom.store(b, relaxed)
OwnerPopDec ==
    /\ pool_pc = "running"
    /\ owner_pc = "idle"
    /\ owner_b' = bottom - 1
    /\ bottom' = bottom - 1
    /\ owner_pc' = "pop_fence"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, top, top_hist, owner_top_min, bottom_vis, buf, buf_vis,
                   next_push, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

\* pop(): step 3: atomic_thread_fence(seq_cst) flushes bottom decrement to thieves
\* and synchronizes owner's view of top.
OwnerPopFence ==
    /\ owner_pc = "pop_fence"
    /\ bottom_vis' = bottom
    /\ owner_top_min' = top
    /\ owner_pc' = "pop_load_top"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, top, top_hist, bottom, buf, buf_vis,
                   next_push, owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

\* pop(): step 4: t = top.load(relaxed) (may read any v \in top_hist with v >= owner_top_min)
OwnerPopLoadTop ==
    /\ owner_pc = "pop_load_top"
    /\ \E t \in top_hist :
        /\ t >= owner_top_min
        /\ owner_top_min' = t
        /\ owner_t' = t
        /\ IF t <= owner_b
           THEN /\ owner_item' = buf[owner_b % Cap]
                /\ owner_pc' = IF t = owner_b THEN "pop_cas" ELSE "pop_commit_multi"
           ELSE /\ owner_item' = EmptySlot
                /\ owner_pc' = "pop_restore"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, top, top_hist, bottom, bottom_vis,
                   buf, buf_vis, next_push, owner_b,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

\* pop(): t < b fast path (no race with thief's top)
OwnerPopCommitMulti ==
    /\ owner_pc = "pop_commit_multi"
    /\ dup_err' = (dup_err \/ (owner_item \in (popped \cup stolen)))
    /\ popped' = popped \cup {owner_item}
    /\ owner_pc' = "idle"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, top, top_hist, owner_top_min, bottom, bottom_vis,
                   buf, buf_vis, next_push, owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, stolen, bad_read_err>>

\* pop(): t == b single-element race -> cmpxchgStrong(top, t, t+1, seq_cst)
OwnerPopCas ==
    /\ owner_pc = "pop_cas"
    /\ IF top = owner_t
       THEN /\ top' = owner_t + 1
            /\ top_hist' = top_hist \cup {owner_t + 1}
            /\ owner_top_min' = owner_t + 1
            /\ dup_err' = (dup_err \/ (owner_item \in (popped \cup stolen)))
            /\ popped' = popped \cup {owner_item}
       ELSE /\ top' = top
            /\ top_hist' = top_hist
            /\ owner_top_min' = top
            /\ dup_err' = dup_err
            /\ popped' = popped
    /\ owner_pc' = "pop_restore"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, bottom, bottom_vis,
                   buf, buf_vis, next_push, owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, stolen, bad_read_err>>

\* pop(): restore bottom = owner_b + 1 (after empty or t == b)
OwnerPopRestore ==
    /\ owner_pc = "pop_restore"
    /\ bottom' = owner_b + 1
    /\ bottom_vis' = owner_b + 1
    /\ owner_pc' = "idle"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, top, top_hist, owner_top_min, buf, buf_vis,
                   next_push, owner_b, owner_t, owner_item,
                   thief_pc, thief_t, thief_b, thief_item,
                   pushed, popped, stolen, dup_err, bad_read_err>>

\* steal(): step 1: t = top.load(acquire)
ThiefStealLoadTop ==
    /\ worker_pc = "active"
    /\ thief_pc = "idle"
    /\ thief_t' = top
    /\ thief_pc' = "steal_load_b"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, top, top_hist, owner_top_min, bottom, bottom_vis,
                   buf, buf_vis, next_push, owner_pc, owner_b, owner_t, owner_item,
                   thief_b, thief_item, pushed, popped, stolen, dup_err, bad_read_err>>

\* steal(): step 2-3: fence(seq_cst); b = bottom.load(acquire) (sees bottom_vis)
ThiefStealLoadBottom ==
    /\ thief_pc = "steal_load_b"
    /\ thief_b' = bottom_vis
    /\ IF thief_t < bottom_vis
       THEN thief_pc' = "steal_read"
       ELSE thief_pc' = "idle"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, top, top_hist, owner_top_min, bottom, bottom_vis,
                   buf, buf_vis, next_push, owner_pc, owner_b, owner_t, owner_item,
                   thief_t, thief_item, pushed, popped, stolen, dup_err, bad_read_err>>

\* steal(): step 4: read buf[t % Cap] (from thief-visible buf_vis)
ThiefStealRead ==
    /\ thief_pc = "steal_read"
    /\ LET x == buf_vis[thief_t % Cap] IN
        /\ thief_item' = x
        /\ bad_read_err' = (bad_read_err \/ (x = EmptySlot))
    /\ thief_pc' = "steal_cas"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, top, top_hist, owner_top_min, bottom, bottom_vis,
                   buf, buf_vis, next_push, owner_pc, owner_b, owner_t, owner_item,
                   thief_t, thief_b, pushed, popped, stolen, dup_err>>

\* steal(): step 5: cmpxchgStrong(top, t, t+1, seq_cst)
ThiefStealCas ==
    /\ thief_pc = "steal_cas"
    /\ IF top = thief_t
       THEN /\ top' = thief_t + 1
            /\ top_hist' = top_hist \cup {thief_t + 1}
            /\ dup_err' = (dup_err \/ (thief_item \in (popped \cup stolen)))
            /\ stolen' = stolen \cup {thief_item}
       ELSE /\ top' = top
            /\ top_hist' = top_hist
            /\ dup_err' = dup_err
            /\ stolen' = stolen
    /\ thief_pc' = "idle"
    /\ UNCHANGED <<gate, stopping, pool_pc, worker_pc, owner_top_min, bottom, bottom_vis,
                   buf, buf_vis, next_push, owner_pc, owner_b, owner_t, owner_item,
                   thief_t, thief_b, thief_item, pushed, popped, bad_read_err>>

JoinedStutter ==
    /\ pool_pc = "joined"
    /\ UNCHANGED vars

Next ==
    \/ GateRun
    \/ GateCancel
    \/ WorkerObserveGate
    \/ WorkerStartBarrier
    \/ PoolStop
    \/ PoolJoin
    \/ OwnerPushWrite
    \/ OwnerPushPublish
    \/ OwnerPopDec
    \/ OwnerPopFence
    \/ OwnerPopLoadTop
    \/ OwnerPopCommitMulti
    \/ OwnerPopCas
    \/ OwnerPopRestore
    \/ ThiefStealLoadTop
    \/ ThiefStealLoadBottom
    \/ ThiefStealRead
    \/ ThiefStealCas
    \/ JoinedStutter

Spec == Init /\ [][Next]_vars

\* ---- Invariants ----

TypeOK ==
    /\ gate \in {"pending", "running", "cancelled"}
    /\ pool_pc \in {"spawning", "running", "stopping", "joined"}
    /\ worker_pc \in {"wait_gate", "barrier_wait", "active", "exited"}
    /\ top >= 0
    /\ popped \subseteq pushed
    /\ stolen \subseteq pushed

NoTaskWhenCancelled ==
    gate = "cancelled" => worker_pc /= "active"

NoTaskAfterStopping ==
    stopping => worker_pc /= "active"

NoDuplicateDequeue ==
    /\ ~dup_err
    /\ popped \cap stolen = {}

NoUninitializedRead ==
    ~bad_read_err

\* When deque is quiescent, every pushed task is either consumed or still in [top..bottom)
NoLostTask ==
    (owner_pc = "idle" /\ thief_pc = "idle") =>
        Cardinality(popped) + Cardinality(stolen) + (bottom - top) = Cardinality(pushed)
====
