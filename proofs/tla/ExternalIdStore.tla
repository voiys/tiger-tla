------------------------- MODULE ExternalIdStore -------------------------
EXTENDS Integers, FiniteSets, Sequences, TLC

(*
  Design proof for Step 5B: ID-bearing external fingerprint & row store for
  disk-backed exact state deduplication and liveness graph recording
  (`src/disk_store_fp*.zig`, `src/disk_store_rows.zig`, `src/general_bfs_ck_store.zig`).

  Models:
    - 4 states including a forced 128-bit fingerprint collision (`FP(1) = FP(2) = 1`)
      and a zero-fingerprint state (`FP(4) = 0`)
    - Bounded RAM hot map (`HotCap = 2`) storing `(fp, id)` entries
    - Immutable sorted disk runs storing 20-byte `(FP128, u32 ID)` pairs
    - Binary-carry k-way merge compaction across runs
    - Append-only ID-ordered external row store `rows[id]`
    - Liveness graph edge recording `(src_id, dst_id)` across spills, merges,
      collisions, and back-edges (cycles)
*)

CONSTANTS
    HotCap,
    MaxSteps,
    BugDropIdOnSpill,
    BugDedupEqualFpOnMerge,
    BugStopAtFirstFpMatch,
    BugReassignIdOnCompact

VARIABLES
    nextId,        \* Next monotonic state ID to assign (0, 1, 2, ...)
    hot,           \* Set of <<fp, id>> currently in RAM hot table
    runs,          \* Sequence of disk runs; each run is a set of <<fp, id>>
    rows,          \* Sequence of states indexed 1..nextId (represents 0-based id + 1)
    edges,         \* Set of <<src_id, dst_id>> recorded for liveness graph
    oracleId,      \* [s \in oracleStates |-> assigned id]
    oracleEdges,   \* Set of <<src_state, dst_state>> transitions observed
    steps,         \* Bounded step counter
    sawSpill,      \* Reachability flag
    sawCompact,    \* Reachability flag
    sawCycleDisk   \* Reachability flag: back-edge hit on disk after spill

vars == <<nextId, hot, runs, rows, edges, oracleId, oracleEdges,
          steps, sawSpill, sawCompact, sawCycleDisk>>

States == 1..4
DiskSeenSentinel == 99

\* Deliberate FP collision: states 1 and 2 share FP = 1; state 4 has FP = 0.
FP(s) == IF s \in {1, 2} THEN 1 ELSE IF s = 3 THEN 2 ELSE 0

\* Transition graph with collision siblings, zero-FP state, and a cycle back to state 1.
NextStateOf(s) ==
    CASE s = 1 -> {2, 3}
      [] s = 2 -> {4, 1}
      [] s = 3 -> {1, 4}
      [] s = 4 -> {1, 2}

AllDiskPairs ==
    UNION { runs[i] : i \in 1..Len(runs) }

AllStoredPairs == hot \cup AllDiskPairs

\* Look up candidate IDs matching FP(s) across hot and all disk runs.
MatchingIds(s) ==
    LET fp == FP(s)
        hotIds == { p[2] : p \in { q \in hot : q[1] = fp } }
        diskIds == { p[2] : p \in { q \in AllDiskPairs : q[1] = fp } }
    IN hotIds \cup diskIds

LookupId(s) ==
    LET fp == FP(s)
        cands == MatchingIds(s)
        exact == { id \in cands : id < Len(rows) /\ rows[id + 1] = s }
        onDisk == \E p \in AllDiskPairs : p[1] = fp /\ p[2] \in exact
        onHot == \E p \in hot : p[1] = fp /\ p[2] \in exact
    IN IF cands = {} THEN -1
       ELSE IF BugStopAtFirstFpMatch THEN
          CHOOSE id \in cands : \A id2 \in cands : id <= id2
       ELSE IF exact = {} THEN -1
       ELSE IF BugDropIdOnSpill /\ onDisk /\ ~onHot THEN DiskSeenSentinel
       ELSE CHOOSE id \in exact : TRUE

Init ==
    /\ nextId = 1
    /\ hot = { <<FP(1), 0>> }
    /\ runs = << >>
    /\ rows = << 1 >>
    /\ edges = {}
    /\ oracleId = (1 :> 0)
    /\ oracleEdges = {}
    /\ steps = 0
    /\ sawSpill = FALSE
    /\ sawCompact = FALSE
    /\ sawCycleDisk = FALSE

\* Discover edge src -> dst from an already-discovered src state.
DiscoverEdge(src, dst) ==
    /\ steps < MaxSteps
    /\ src \in DOMAIN oracleId
    /\ dst \in NextStateOf(src)
    /\ <<src, dst>> \notin oracleEdges
    /\ Cardinality(hot) < HotCap \/ LookupId(dst) /= -1
    /\ LET srcId == oracleId[src]
           found == LookupId(dst)
           hitDisk == found /= -1 /\ \E p \in AllDiskPairs : p[1] = FP(dst) /\ p[2] = found
       IN IF found /= -1 THEN
             /\ edges' = edges \cup { <<srcId, found>> }
             /\ oracleEdges' = oracleEdges \cup { <<src, dst>> }
             /\ sawCycleDisk' = (sawCycleDisk \/ (hitDisk /\ dst = 1))
             /\ steps' = steps + 1
             /\ UNCHANGED <<nextId, hot, runs, rows, oracleId, sawSpill, sawCompact>>
          ELSE
             /\ LET nid == nextId
                IN /\ nextId' = nextId + 1
                   /\ hot' = hot \cup { <<FP(dst), nid>> }
                   /\ rows' = Append(rows, dst)
                   /\ edges' = edges \cup { <<srcId, nid>> }
                   /\ oracleId' = oracleId @@ (dst :> nid)
                   /\ oracleEdges' = oracleEdges \cup { <<src, dst>> }
                   /\ steps' = steps + 1
                   /\ UNCHANGED <<runs, sawSpill, sawCompact, sawCycleDisk>>

\* Flush RAM hot table into a new immutable sorted disk run.
SpillHot ==
    /\ steps < MaxSteps
    /\ hot /= {}
    /\ Len(runs) < 3
    /\ runs' = Append(runs, hot)
    /\ hot' = {}
    /\ sawSpill' = TRUE
    /\ steps' = steps + 1
    /\ UNCHANGED <<nextId, rows, edges, oracleId, oracleEdges, sawCompact, sawCycleDisk>>

\* Merge two disk runs into one sorted run.
CompactRuns ==
    /\ steps < MaxSteps
    /\ Len(runs) >= 2
    /\ LET merged == runs[1] \cup runs[2]
           outRun ==
               IF BugDedupEqualFpOnMerge THEN
                   { p \in merged : \A q \in merged : q[1] = p[1] => p[2] <= q[2] }
               ELSE IF BugReassignIdOnCompact THEN
                   { <<p[1], p[2] + 10>> : p \in merged }
               ELSE
                   merged
           tailRuns == IF Len(runs) > 2 THEN SubSeq(runs, 3, Len(runs)) ELSE << >>
       IN /\ runs' = Append(tailRuns, outRun)
          /\ sawCompact' = TRUE
          /\ steps' = steps + 1
          /\ UNCHANGED <<nextId, hot, rows, edges, oracleId, oracleEdges,
                         sawSpill, sawCycleDisk>>

Next ==
    \/ \E src \in States, dst \in States : DiscoverEdge(src, dst)
    \/ SpillHot
    \/ CompactRuns

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Safety Invariants
\* ---------------------------------------------------------------------------

TypeOK ==
    /\ nextId \in 1..5
    /\ Len(rows) = nextId
    /\ steps \in 0..MaxSteps
    /\ sawSpill \in BOOLEAN
    /\ sawCompact \in BOOLEAN
    /\ sawCycleDisk \in BOOLEAN

\* 1. Every discovered state's (FP, ID) pair remains stored in hot or some disk run.
NoLostIds ==
    \A s \in DOMAIN oracleId :
        <<FP(s), oracleId[s]>> \in AllStoredPairs

\* 2. Every stored ID points to its immutable original row; no IDs reassigned or out of range.
StableIdsAndRows ==
    /\ \A s \in DOMAIN oracleId :
        /\ oracleId[s] >= 0
        /\ oracleId[s] < Len(rows)
        /\ rows[oracleId[s] + 1] = s
    /\ \A p \in AllStoredPairs :
        /\ p[2] >= 0
        /\ p[2] < Len(rows)
        /\ FP(rows[p[2] + 1]) = p[1]

\* 3. Exact bijection between discovered states and IDs (no collision aliasing or dup IDs).
ExactIdBijection ==
    /\ Cardinality(DOMAIN oracleId) = nextId
    /\ \A s1, s2 \in DOMAIN oracleId :
        oracleId[s1] = oracleId[s2] => s1 = s2

\* 4. Recorded liveness graph edges match oracle transitions with exact stable IDs.
GraphEdgesExact ==
    /\ \A e \in oracleEdges : e[1] \in DOMAIN oracleId /\ e[2] \in DOMAIN oracleId
    /\ edges = { <<oracleId[e[1]], oracleId[e[2]]>> : e \in oracleEdges }

ProtocolSound ==
    /\ TypeOK
    /\ NoLostIds
    /\ StableIdsAndRows
    /\ ExactIdBijection
    /\ GraphEdgesExact

\* Pure state-predicate reachability observations (for ttla suite)
ObsSpilled == sawSpill
ObsCompacted == sawCompact
ObsCollisionBothStored == 1 \in DOMAIN oracleId /\ 2 \in DOMAIN oracleId
ObsZeroFpStored == 4 \in DOMAIN oracleId
ObsCycleDiskHit == sawCycleDisk
=============================================================================
