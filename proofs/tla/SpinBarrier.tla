---- MODULE SpinBarrier ----
\* Model of src/spin_barrier.zig:27-71 (generation wrap, ABA, Dekker waiters/generation park).
\*
\* Each thread executes Rounds barrier phases. `generation` wraps modulo GenMod
\* (default 2, the tightest possible wrap-around to stress ABA).
\* The `park` path models the seq_cst Dekker handshake:
\*   releaser: arrived.store(0); generation.store(gen +% 1, seq_cst); read waiters (seq_cst)
\*   waiter:   waiters.fetchAdd(1, seq_cst); read generation (seq_cst); futexWait(gen)
\*
\* Note: CHECK_DEADLOCK TRUE catches any lost wakeup where waiters park forever.
EXTENDS Naturals, FiniteSets

CONSTANTS
    Threads,    \* e.g. {1, 2, 3}
    Rounds,     \* number of barrier phases (e.g. 3 with GenMod=2 forces 2 wraps)
    GenMod      \* wrap modulus for generation (prod: 2^32, model: 2)

ASSUME
    /\ Cardinality(Threads) >= 2
    /\ Rounds >= 1
    /\ GenMod >= 2

VARIABLES
    arrived,        \* 0..N arrival counter
    generation,     \* 0..(GenMod-1) wrapping generation counter
    waiters,        \* 0..N count of threads inside park()
    sleeping,       \* [t \in Threads -> BOOLEAN] parked in futexWait
    pc,             \* [t \in Threads -> line-level program counter]
    my_gen,         \* [t \in Threads -> generation loaded at entry to wait()]
    my_prev,        \* [t \in Threads -> value returned by arrived.fetchAdd(1)]
    round,          \* [t \in Threads -> current round 1..(Rounds+1)]
    slot,           \* [t \in Threads -> last published round value]
    mismatch        \* TRUE if a thread ever observed stale peer data after barrier

vars == <<arrived, generation, waiters, sleeping, pc, my_gen, my_prev, round, slot, mismatch>>

N == Cardinality(Threads)

Init ==
    /\ arrived = 0
    /\ generation = 0
    /\ waiters = 0
    /\ sleeping = [t \in Threads |-> FALSE]
    /\ pc = [t \in Threads |-> "ready"]
    /\ my_gen = [t \in Threads |-> 0]
    /\ my_prev = [t \in Threads |-> 0]
    /\ round = [t \in Threads |-> 1]
    /\ slot = [t \in Threads |-> 0]
    /\ mismatch = FALSE

\* Write peer-visible slot value (.release) and enter wait()
EnterWait(t) ==
    /\ pc[t] = "ready"
    /\ round[t] <= Rounds
    /\ slot' = [slot EXCEPT ![t] = round[t]]
    /\ pc' = [pc EXCEPT ![t] = "load_gen"]
    /\ UNCHANGED <<arrived, generation, waiters, sleeping, my_gen, my_prev, round, mismatch>>

\* spin_barrier.zig:32: const gen = self.generation.load(.acquire);
LoadGen(t) ==
    /\ pc[t] = "load_gen"
    /\ my_gen' = [my_gen EXCEPT ![t] = generation]
    /\ pc' = [pc EXCEPT ![t] = "fetch_add"]
    /\ UNCHANGED <<arrived, generation, waiters, sleeping, my_prev, round, slot, mismatch>>

\* spin_barrier.zig:33-34: const prev = self.arrived.fetchAdd(1, .acq_rel);
FetchAddArrived(t) ==
    /\ pc[t] = "fetch_add"
    /\ my_prev' = [my_prev EXCEPT ![t] = arrived]
    /\ arrived' = arrived + 1
    /\ pc' = [pc EXCEPT ![t] = IF arrived + 1 = N THEN "reset_arrived" ELSE "check_gen"]
    /\ UNCHANGED <<generation, waiters, sleeping, my_gen, round, slot, mismatch>>

\* spin_barrier.zig:36: self.arrived.store(0, .monotonic);
ResetArrived(t) ==
    /\ pc[t] = "reset_arrived"
    /\ arrived' = 0
    /\ pc' = [pc EXCEPT ![t] = "store_gen"]
    /\ UNCHANGED <<generation, waiters, sleeping, my_gen, my_prev, round, slot, mismatch>>

\* spin_barrier.zig:37: self.generation.store(gen +% 1, .seq_cst);
StoreGen(t) ==
    /\ pc[t] = "store_gen"
    /\ generation' = (my_gen[t] + 1) % GenMod
    /\ pc' = [pc EXCEPT ![t] = "check_waiters"]
    /\ UNCHANGED <<arrived, waiters, sleeping, my_gen, my_prev, round, slot, mismatch>>

\* spin_barrier.zig:38-45: if (self.waiters.load(.seq_cst) != 0) futexWake(all);
CheckWaitersAndWake(t) ==
    /\ pc[t] = "check_waiters"
    /\ IF waiters /= 0
       THEN sleeping' = [u \in Threads |-> FALSE]
       ELSE sleeping' = sleeping
    /\ pc' = [pc EXCEPT ![t] = "after"]
    /\ UNCHANGED <<arrived, generation, waiters, my_gen, my_prev, round, slot, mismatch>>

\* spin_barrier.zig:48-55: while (self.generation.load(.acquire) == gen) { spin / park(gen); }
CheckGenLoop(t) ==
    /\ pc[t] = "check_gen"
    /\ IF generation = my_gen[t]
       THEN pc' = [pc EXCEPT ![t] = "park_inc"]
       ELSE pc' = [pc EXCEPT ![t] = "after"]
    /\ UNCHANGED <<arrived, generation, waiters, sleeping, my_gen, my_prev, round, slot, mismatch>>

\* spin_barrier.zig:61: _ = self.waiters.fetchAdd(1, .seq_cst);
ParkIncWaiters(t) ==
    /\ pc[t] = "park_inc"
    /\ waiters' = waiters + 1
    /\ pc' = [pc EXCEPT ![t] = "park_check"]
    /\ UNCHANGED <<arrived, generation, sleeping, my_gen, my_prev, round, slot, mismatch>>

\* spin_barrier.zig:63: if (self.generation.load(.seq_cst) == gen) futexWait(gen);
ParkCheckGen(t) ==
    /\ pc[t] = "park_check"
    /\ IF generation = my_gen[t]
       THEN pc' = [pc EXCEPT ![t] = "park_futex"]
       ELSE pc' = [pc EXCEPT ![t] = "park_dec"]
    /\ UNCHANGED <<arrived, generation, waiters, sleeping, my_gen, my_prev, round, slot, mismatch>>

\* spin_barrier.zig:65-69: atomic kernel futexWait(&generation, gen) check
ParkFutexWait(t) ==
    /\ pc[t] = "park_futex"
    /\ IF generation = my_gen[t]
       THEN /\ sleeping' = [sleeping EXCEPT ![t] = TRUE]
            /\ pc' = [pc EXCEPT ![t] = "park_sleeping"]
       ELSE /\ sleeping' = sleeping
            /\ pc' = [pc EXCEPT ![t] = "park_dec"]
    /\ UNCHANGED <<arrived, generation, waiters, my_gen, my_prev, round, slot, mismatch>>

\* Wakeup from futexWake (or spurious wakeup)
ParkWake(t) ==
    /\ pc[t] = "park_sleeping"
    /\ ~sleeping[t]
    /\ pc' = [pc EXCEPT ![t] = "park_dec"]
    /\ UNCHANGED <<arrived, generation, waiters, sleeping, my_gen, my_prev, round, slot, mismatch>>

\* spin_barrier.zig:62: defer _ = self.waiters.fetchSub(1, .acq_rel);
ParkDecWaiters(t) ==
    /\ pc[t] = "park_dec"
    /\ waiters' = waiters - 1
    /\ pc' = [pc EXCEPT ![t] = "check_gen"]
    /\ UNCHANGED <<arrived, generation, sleeping, my_gen, my_prev, round, slot, mismatch>>

\* Verify every peer already published at least this thread's round value
AfterBarrier(t) ==
    /\ pc[t] = "after"
    /\ mismatch' = (mismatch \/ (\E u \in Threads : slot[u] < round[t]))
    /\ round' = [round EXCEPT ![t] = @ + 1]
    /\ pc' = [pc EXCEPT ![t] = IF round[t] + 1 > Rounds THEN "done" ELSE "ready"]
    /\ UNCHANGED <<arrived, generation, waiters, sleeping, my_gen, my_prev, slot>>

AllDone ==
    /\ \A t \in Threads : pc[t] = "done"
    /\ UNCHANGED vars

Next ==
    \/ \E t \in Threads :
        \/ EnterWait(t)
        \/ LoadGen(t)
        \/ FetchAddArrived(t)
        \/ ResetArrived(t)
        \/ StoreGen(t)
        \/ CheckWaitersAndWake(t)
        \/ CheckGenLoop(t)
        \/ ParkIncWaiters(t)
        \/ ParkCheckGen(t)
        \/ ParkFutexWait(t)
        \/ ParkWake(t)
        \/ ParkDecWaiters(t)
        \/ AfterBarrier(t)
    \/ AllDone

Spec == Init /\ [][Next]_vars

\* ---- Invariants ----

TypeOK ==
    /\ arrived \in 0..N
    /\ generation \in 0..(GenMod - 1)
    /\ waiters \in 0..N
    /\ \A t \in Threads : round[t] \in 1..(Rounds + 1)

ArrivedInBounds ==
    \A t \in Threads : pc[t] = "fetch_add" => arrived < N

NoDataMismatch ==
    ~mismatch

\* No thread may lag more than 1 round behind another thread
RoundsWithinOne ==
    \A t, u \in Threads : round[t] <= round[u] + 1

\* When every thread finishes, generation matches Rounds mod GenMod and waiters = 0
CleanFinalState ==
    (\A t \in Threads : pc[t] = "done") =>
        /\ arrived = 0
        /\ waiters = 0
        /\ generation = (Rounds % GenMod)
        /\ \A t \in Threads : ~sleeping[t]
====
