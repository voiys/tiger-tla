---- MODULE PortfolioCoord ----
\* Model of RaceCoord cmpxchgStrong winner-claim protocol and finish_outcome()
\* (src/portfolio_coord.zig:112-249 and src/portfolio.zig:326-340).
\*
\* Three concurrent racers:
\*   - hunter: try_claim_bug(hunter_walk, res.status = "invariant")
\*   - bfs:    try_claim_bfs(res.status \in {"ok", "invariant"})
\*   - ic3:    try_claim_ic3(res.status \in {"ok", "invariant", "runtime_error"},
\*                           symbolic_proved, cov_ok)
\*
\* Ground-truth `has_bug` tracks whether the spec actually violates an invariant:
\*   - If has_bug = TRUE, uncancelled exhaustive BFS and sound IC3 cannot return "ok".
\*   - If has_bug = FALSE, hunters and sound IC3 cannot return "invariant".
EXTENDS Naturals, FiniteSets

CONSTANTS
    IncludeIc3  \* BOOLEAN (TRUE to include IC3 racer)

VARIABLES
    has_bug,            \* ground-truth spec property chosen in Init
    done,               \* "running" | "hunter_bug" | "bfs_done" | "ic3_done"
    stop_bfs,           \* atomic bool flag signaled by hunter/ic3 winners
    lock_holder,        \* "none" | "hunter" | "bfs" | "ic3" | "finisher"
    winner,             \* "none" | "hunter_walk" | "bfs" | "ic3"
    winner_status,      \* "none" | "ok" | "invariant" | "runtime_error"
    winner_symbolic,    \* BOOLEAN
    winner_cov_ok,      \* BOOLEAN
    claims,             \* set of racers whose try_claim_* returned TRUE
    \* Per-racer program counters
    h_pc,               \* "idle" | "signal_stop" | "lock" | "write" | "done"
    b_pc,               \* "idle" | "cas" | "lock" | "write" | "done"
    b_cancelled,        \* bool loaded from stop_bfs in try_claim_bfs
    b_status,           \* "ok" | "invariant"
    i_pc,               \* "idle" | "cas" | "signal_stop" | "lock" | "write" | "done"
    i_status,           \* "ok" | "invariant" | "runtime_error"
    i_symbolic,         \* BOOLEAN
    i_cov_ok,           \* BOOLEAN
    fin_pc              \* "waiting" | "done"

vars == <<has_bug, done, stop_bfs, lock_holder, winner, winner_status,
          winner_symbolic, winner_cov_ok, claims,
          h_pc, b_pc, b_cancelled, b_status,
          i_pc, i_status, i_symbolic, i_cov_ok, fin_pc>>

Init ==
    /\ has_bug \in BOOLEAN
    /\ done = "running"
    /\ stop_bfs = FALSE
    /\ lock_holder = "none"
    /\ winner = "none"
    /\ winner_status = "none"
    /\ winner_symbolic = FALSE
    /\ winner_cov_ok = FALSE
    /\ claims = {}
    /\ h_pc = "idle"
    /\ b_pc = "idle"
    /\ b_cancelled = FALSE
    /\ b_status = "ok"
    /\ i_pc = IF IncludeIc3 THEN "idle" ELSE "done"
    /\ i_status = "ok"
    /\ i_symbolic = FALSE
    /\ i_cov_ok = FALSE
    /\ fin_pc = "waiting"

\* ---- Hunter: try_claim_bug (portfolio_coord.zig:144-169) ----
\* Soundness: hunters only claim with a real counterexample (has_bug => invariant).
HunterCas ==
    /\ h_pc = "idle"
    /\ has_bug
    /\ IF done = "running"
       THEN /\ done' = "hunter_bug"
            /\ claims' = claims \cup {"hunter"}
            /\ h_pc' = "signal_stop"
       ELSE /\ done' = done
            /\ claims' = claims
            /\ h_pc' = "done"
    /\ UNCHANGED <<has_bug, stop_bfs, lock_holder, winner, winner_status,
                   winner_symbolic, winner_cov_ok,
                   b_pc, b_cancelled, b_status,
                   i_pc, i_status, i_symbolic, i_cov_ok, fin_pc>>

HunterSignalStop ==
    /\ h_pc = "signal_stop"
    /\ stop_bfs' = TRUE
    /\ h_pc' = "lock"
    /\ UNCHANGED <<has_bug, done, lock_holder, winner, winner_status,
                   winner_symbolic, winner_cov_ok, claims,
                   b_pc, b_cancelled, b_status,
                   i_pc, i_status, i_symbolic, i_cov_ok, fin_pc>>

HunterLock ==
    /\ h_pc = "lock"
    /\ lock_holder = "none"
    /\ lock_holder' = "hunter"
    /\ h_pc' = "write"
    /\ UNCHANGED <<has_bug, done, stop_bfs, winner, winner_status,
                   winner_symbolic, winner_cov_ok, claims,
                   b_pc, b_cancelled, b_status,
                   i_pc, i_status, i_symbolic, i_cov_ok, fin_pc>>

HunterWriteUnlock ==
    /\ h_pc = "write"
    /\ winner' = "hunter_walk"
    /\ winner_status' = "invariant"
    /\ winner_symbolic' = FALSE
    /\ winner_cov_ok' = FALSE
    /\ lock_holder' = "none"
    /\ h_pc' = "done"
    /\ UNCHANGED <<has_bug, done, stop_bfs, claims,
                   b_pc, b_cancelled, b_status,
                   i_pc, i_status, i_symbolic, i_cov_ok, fin_pc>>

\* Hunter finishes cleanly without finding a bug (e.g. budget exhausted or no bug)
HunterNoBug ==
    /\ h_pc = "idle"
    /\ h_pc' = "done"
    /\ UNCHANGED <<has_bug, done, stop_bfs, lock_holder, winner, winner_status,
                   winner_symbolic, winner_cov_ok, claims,
                   b_pc, b_cancelled, b_status,
                   i_pc, i_status, i_symbolic, i_cov_ok, fin_pc>>

\* ---- BFS: try_claim_bfs (portfolio_coord.zig:173-199) ----
\* Step 1: check stop_bfs (.acquire); reject .ok if cancelled!
BfsCheckCancel ==
    /\ b_pc = "idle"
    /\ \E st \in {"ok", "invariant"} :
        /\ (st = "ok" => (stop_bfs \/ ~has_bug))
        /\ (st = "invariant" => has_bug)
        /\ b_status' = st
        /\ b_cancelled' = stop_bfs
        /\ IF stop_bfs /\ st = "ok"
           THEN b_pc' = "done"
           ELSE b_pc' = "cas"
    /\ UNCHANGED <<has_bug, done, stop_bfs, lock_holder, winner, winner_status,
                   winner_symbolic, winner_cov_ok, claims,
                   h_pc, i_pc, i_status, i_symbolic, i_cov_ok, fin_pc>>

BfsCas ==
    /\ b_pc = "cas"
    /\ IF done = "running"
       THEN /\ done' = "bfs_done"
            /\ claims' = claims \cup {"bfs"}
            /\ b_pc' = "lock"
       ELSE /\ done' = done
            /\ claims' = claims
            /\ b_pc' = "done"
    /\ UNCHANGED <<has_bug, stop_bfs, lock_holder, winner, winner_status,
                   winner_symbolic, winner_cov_ok,
                   h_pc, b_cancelled, b_status,
                   i_pc, i_status, i_symbolic, i_cov_ok, fin_pc>>

BfsLock ==
    /\ b_pc = "lock"
    /\ lock_holder = "none"
    /\ lock_holder' = "bfs"
    /\ b_pc' = "write"
    /\ UNCHANGED <<has_bug, done, stop_bfs, winner, winner_status,
                   winner_symbolic, winner_cov_ok, claims,
                   h_pc, b_cancelled, b_status,
                   i_pc, i_status, i_symbolic, i_cov_ok, fin_pc>>

BfsWriteUnlock ==
    /\ b_pc = "write"
    /\ winner' = "bfs"
    /\ winner_status' = b_status
    /\ winner_symbolic' = FALSE
    /\ winner_cov_ok' = FALSE
    /\ lock_holder' = "none"
    /\ b_pc' = "done"
    /\ UNCHANGED <<has_bug, done, stop_bfs, claims,
                   h_pc, b_cancelled, b_status,
                   i_pc, i_status, i_symbolic, i_cov_ok, fin_pc>>

\* ---- IC3: try_claim_ic3 (portfolio_coord.zig:202-236) ----
Ic3Validate ==
    /\ i_pc = "idle"
    /\ \E st \in {"ok", "invariant", "runtime_error"}, sym \in BOOLEAN, cov \in BOOLEAN :
        \* Soundness of solver: symbolic_proved => (status = "ok" /\ ~has_bug)
        /\ (sym => (st = "ok" /\ ~has_bug))
        /\ (st = "invariant" => has_bug)
        /\ i_status' = st
        /\ i_symbolic' = sym
        /\ i_cov_ok' = cov
        /\ LET valid_pass == (st = "ok" /\ sym /\ cov)
               valid_bug  == (st = "invariant")
           IN IF valid_pass \/ valid_bug
              THEN i_pc' = "cas"
              ELSE i_pc' = "done"
    /\ UNCHANGED <<has_bug, done, stop_bfs, lock_holder, winner, winner_status,
                   winner_symbolic, winner_cov_ok, claims,
                   h_pc, b_pc, b_cancelled, b_status, fin_pc>>

Ic3Cas ==
    /\ i_pc = "cas"
    /\ IF done = "running"
       THEN /\ done' = "ic3_done"
            /\ claims' = claims \cup {"ic3"}
            /\ i_pc' = "signal_stop"
       ELSE /\ done' = done
            /\ claims' = claims
            /\ i_pc' = "done"
    /\ UNCHANGED <<has_bug, stop_bfs, lock_holder, winner, winner_status,
                   winner_symbolic, winner_cov_ok,
                   h_pc, b_pc, b_cancelled, b_status,
                   i_status, i_symbolic, i_cov_ok, fin_pc>>

Ic3SignalStop ==
    /\ i_pc = "signal_stop"
    /\ stop_bfs' = TRUE
    /\ i_pc' = "lock"
    /\ UNCHANGED <<has_bug, done, lock_holder, winner, winner_status,
                   winner_symbolic, winner_cov_ok, claims,
                   h_pc, b_pc, b_cancelled, b_status,
                   i_status, i_symbolic, i_cov_ok, fin_pc>>

Ic3Lock ==
    /\ i_pc = "lock"
    /\ lock_holder = "none"
    /\ lock_holder' = "ic3"
    /\ i_pc' = "write"
    /\ UNCHANGED <<has_bug, done, stop_bfs, winner, winner_status,
                   winner_symbolic, winner_cov_ok, claims,
                   h_pc, b_pc, b_cancelled, b_status,
                   i_status, i_symbolic, i_cov_ok, fin_pc>>

Ic3WriteUnlock ==
    /\ i_pc = "write"
    /\ winner' = "ic3"
    /\ winner_status' = i_status
    /\ winner_symbolic' = i_symbolic
    /\ winner_cov_ok' = i_cov_ok
    /\ lock_holder' = "none"
    /\ i_pc' = "done"
    /\ UNCHANGED <<has_bug, done, stop_bfs, claims,
                   h_pc, b_pc, b_cancelled, b_status,
                   i_status, i_symbolic, i_cov_ok, fin_pc>>

\* ---- finish_outcome() after all threads join (portfolio.zig:326-340) ----
FinishOutcome ==
    /\ fin_pc = "waiting"
    /\ h_pc = "done" /\ b_pc = "done" /\ i_pc = "done"
    /\ lock_holder = "none"
    /\ fin_pc' = "done"
    /\ UNCHANGED <<has_bug, done, stop_bfs, lock_holder, winner, winner_status,
                   winner_symbolic, winner_cov_ok, claims,
                   h_pc, b_pc, b_cancelled, b_status,
                   i_pc, i_status, i_symbolic, i_cov_ok>>

DoneStutter ==
    /\ fin_pc = "done"
    /\ UNCHANGED vars

Next ==
    \/ HunterCas
    \/ HunterSignalStop
    \/ HunterLock
    \/ HunterWriteUnlock
    \/ HunterNoBug
    \/ BfsCheckCancel
    \/ BfsCas
    \/ BfsLock
    \/ BfsWriteUnlock
    \/ Ic3Validate
    \/ Ic3Cas
    \/ Ic3SignalStop
    \/ Ic3Lock
    \/ Ic3WriteUnlock
    \/ FinishOutcome
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

\* ---- Invariants ----

TypeOK ==
    /\ done \in {"running", "hunter_bug", "bfs_done", "ic3_done"}
    /\ winner \in {"none", "hunter_walk", "bfs", "ic3"}
    /\ winner_status \in {"none", "ok", "invariant", "runtime_error"}

AtMostOneWinner ==
    Cardinality(claims) <= 1

DoneMatchesWinner ==
    (fin_pc = "done" /\ claims /= {}) =>
        /\ winner /= "none"
        /\ (done = "hunter_bug" => winner = "hunter_walk")
        /\ (done = "bfs_done" => winner = "bfs")
        /\ (done = "ic3_done" => winner = "ic3")

CancelledBfsNeverClaimsOk ==
    b_cancelled => ~(winner = "bfs" /\ winner_status = "ok")

SoundBfsOk ==
    (winner = "bfs" /\ winner_status = "ok") => ~has_bug

SoundIc3Ok ==
    (winner = "ic3" /\ winner_status = "ok") =>
        (winner_symbolic /\ winner_cov_ok /\ ~has_bug)

Ic3NeverClaimsRuntimeError ==
    ~(winner = "ic3" /\ winner_status = "runtime_error")

StopFlagSetAfterBugOrIc3 ==
    (fin_pc = "done" /\ done \in {"hunter_bug", "ic3_done"}) => stop_bfs
====
