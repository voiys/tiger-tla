---- MODULE PackedSymView ----
\* Design proof for packed SYMMETRY+VIEW canonicalization and checkpoint/recover:
\* - src/general_bfs_psym_view.zig:60-137   (prepare, destination, walk -> inverse/bits)
\* - src/general_bfs_psym_view.zig:162-327  (Cursor.set, winner, filter, filter_set)
\* - src/general_bfs_psym_view.zig:329-354  (Cursor.project -> hash.var_term128)
\* - src/general_bfs_fast_fpset.zig:673-681 (var_term128 non-zero vfp precondition)
\* - src/packed_row_pack.zig:244-253        (raw_word_fp non-zero mapping)
\* - src/general_bfs_dsym_full.zig:49-129   (scatter, compare, inv_fwd)
\* - src/general_bfs_ck_ckpt_save.zig:51,83 (model_signature, save_checkpoint)
\* - src/general_bfs_ck_ckpt_load.zig:168-197,270-303 (decode_ckpt_all, state_perm bound)
\* - src/general_bfs_ck_store.zig:360-377   (key_matches_stored exact view_keys check)
EXTENDS Naturals, FiniteSets

CONSTANTS
    BugZeroRawWord,            \* TRUE reproduces BUG-1 (psym_view.zig:340 zero bitset word)
    BugDropExactKeysOnRecover, \* TRUE reproduces BUG-2 (ckpt_load.zig drops view_keys)
    BugWrongVarOrder,          \* TRUE skips hidden var v1 during winner selection
    BugStaleInverse,           \* TRUE uses forward[p] instead of inverse[si][p]
    BugOffByOneWinner          \* TRUE models pre-8c78dc86 p >= perms.len ckpt rejection

SymDom == 1..3
Perms == 1..3
MaxPerm == 3
NumRows == 6
Level1End == 2

MkFcn(a, b, c) == [d \in SymDom |-> IF d = 1 THEN a ELSE IF d = 2 THEN b ELSE c]
ZeroView == <<0, MkFcn(0, 0, 0)>>
EmptyFpMap == [v \in {} |-> 0]
EmptyPermMap == [s \in {} |-> 0]
EmptyViewMap == [s \in {} |-> ZeroView]

\* ---- Cyclic group C3 on SymDom (non-involution: inv(2)=3, inv(3)=2) ----
PermElem(p, x) ==
    IF p = 1 THEN x
    ELSE IF p = 2 THEN (IF x = 1 THEN 2 ELSE IF x = 2 THEN 3 ELSE 1)
    ELSE (IF x = 1 THEN 3 ELSE IF x = 2 THEN 1 ELSE 2)

PermScalar(p, x) == IF x = 0 THEN 0 ELSE PermElem(p, x)

PermInv(p) ==
    IF p = 1 THEN 1
    ELSE IF p = 2 THEN 3
    ELSE 2

\* 3-bit word permutation over SUBSET {1, 2, 3} (src/general_bfs_psym_view.zig:162-177)
PermBits(p, b) ==
    IF p = 1 THEN b
    ELSE IF p = 2 THEN ((b % 4) * 2) + (b \div 4)
    ELSE (b \div 2) + ((b % 2) * 4)

\* Lexicographic rank on fixed_fcn [1..3 -> {0, 1}] (MSB = slot 1)
FcnKey(f) == 4 * f[1] + 2 * f[2] + f[3]

\* ---- Concrete 2-level BFS workload in TLC setup_vars order (v1, v2, v3) ----
\* v1: hidden scalar (0 = fixed constant, 1..3 = symmetric model value)
\* v2: visible raw 3-bit bitset in 0..7 (0 = {} exercises raw zero-word projection)
\*     Note: on a fixed 3-element bitset slot, C3 preserves cardinality, so
\*     3-bit word order agrees with TLC set order ({1}=1<{2}=2<{3}=4; {1,2}=3<{1,3}=5<{2,3}=6).
\* v3: visible fixed_fcn [1..3 -> {0, 1}] stored in 3 permutable flat slots
\* VIEW(row) == <<v2, v3>>
RowOf(i) ==
    IF i = 1 THEN [v1 |-> 2, v2 |-> 0, v3 |-> MkFcn(1, 0, 0)] \* L1: v2={} (BUG-1), win=3 (MaxPerm)
    ELSE IF i = 2 THEN [v1 |-> 1, v2 |-> 2, v3 |-> MkFcn(1, 0, 0)] \* L1: hidden v1 breaks tie vs v2
    ELSE IF i = 3 THEN [v1 |-> 1, v2 |-> 0, v3 |-> MkFcn(0, 0, 1)] \* L2: revisits Row 1 after ckpt
    ELSE IF i = 4 THEN [v1 |-> 3, v2 |-> 2, v3 |-> MkFcn(0, 1, 0)] \* L2: new distinct state, win=2
    ELSE IF i = 5 THEN [v1 |-> 0, v2 |-> 5, v3 |-> MkFcn(0, 1, 0)] \* L2: v1 fixed -> v2 breaks tie
    ELSE [v1 |-> 0, v2 |-> 7, v3 |-> MkFcn(0, 1, 0)]               \* L2: v1,v2 fixed -> v3 breaks tie

\* ---- Independent brute-force TLC ground-truth reference oracle ----
\* Decoupled from implementation operators so mutations cannot hide behind shared helpers.
RefWinner(i) ==
    IF i = 1 THEN 3
    ELSE IF i = 2 THEN 1
    ELSE IF i = 3 THEN 1
    ELSE IF i = 4 THEN 2
    ELSE IF i = 5 THEN 2
    ELSE 2

RefCanonView(i) ==
    IF i = 1 THEN <<0, MkFcn(0, 0, 1)>>
    ELSE IF i = 2 THEN <<2, MkFcn(1, 0, 0)>>
    ELSE IF i = 3 THEN <<0, MkFcn(0, 0, 1)>>
    ELSE IF i = 4 THEN <<4, MkFcn(0, 0, 1)>>
    ELSE IF i = 5 THEN <<3, MkFcn(0, 0, 1)>>
    ELSE <<7, MkFcn(0, 0, 1)>>

RefDistinctViews ==
    { <<0, MkFcn(0, 0, 1)>>,
      <<2, MkFcn(1, 0, 0)>>,
      <<4, MkFcn(0, 0, 1)>>,
      <<3, MkFcn(0, 0, 1)>>,
      <<7, MkFcn(0, 0, 1)>> }

\* ---- Packed SYMMETRY+VIEW implementation under verification ----
InvSlot(d, p) ==
    IF BugStaleInverse THEN PermElem(p, d) ELSE PermElem(PermInv(p), d)

ProjectFcn(p, f) ==
    [d \in SymDom |-> f[InvSlot(d, p)]]

FilterV1(r, mask) ==
    IF BugWrongVarOrder THEN mask
    ELSE {p \in mask : \A q \in mask : PermScalar(p, r.v1) <= PermScalar(q, r.v1)}

FilterV2(r, mask) ==
    {p \in mask : \A q \in mask : PermBits(p, r.v2) <= PermBits(q, r.v2)}

FilterV3(r, mask) ==
    {p \in mask : \A q \in mask : FcnKey(ProjectFcn(p, r.v3)) <= FcnKey(ProjectFcn(q, r.v3))}

SelectPerm(r) ==
    LET m1 == FilterV1(r, Perms)
        m2 == FilterV2(r, m1)
        m3 == FilterV3(r, m2)
    IN IF 1 \in m3 THEN 1 ELSE IF 2 \in m3 THEN 2 ELSE 3

RawWordFp(w) == IF BugZeroRawWord THEN w ELSE w + 1
WinnerBound == IF BugOffByOneWinner THEN 2 ELSE MaxPerm

EmptyCkpt ==
    [saved |-> FALSE, row_idx |-> 1, fps |-> {},
     fp_to_sid |-> EmptyFpMap, state_perm |-> EmptyPermMap, view_keys |-> EmptyViewMap]

VARIABLES
    phase,          \* "select" | "project" | "admit" | "level_end" | "crashed" | "done"
    exact_keys,     \* BOOLEAN: --exact-keys active
    row_idx,        \* 1..NumRows+1: next BFS row to process
    win_p,          \* 0 (unselected) or 1..MaxPerm (selected permutation)
    cur_view,       \* <<v2_img, v3_img>> projected VIEW of current row
    cur_raw_fp,     \* raw word fingerprint passed to var_term128 (must be > 0)
    fps,            \* SUBSET of admitted canonical VIEWs (FastFpSet128 / FpSet)
    fp_to_sid,      \* [vfp \in fps |-> sid] (fps.ids)
    state_perm,     \* [sid \in 1..n |-> win_p] (Checker.state_perm)
    view_keys,      \* [sid \in 1..n |-> vfp] when exact_keys (Checker.view_keys)
    ckpt,           \* durable atomic checkpoint snapshot (checkpoint.tgrd)
    ckpt_recovered  \* BOOLEAN: RecoverFromCkpt executed in this run

vars == <<phase, exact_keys, row_idx, win_p, cur_view, cur_raw_fp, fps,
          fp_to_sid, state_perm, view_keys, ckpt, ckpt_recovered>>

Init ==
    /\ phase = "select"
    /\ exact_keys \in BOOLEAN
    /\ row_idx = 1
    /\ win_p = 0
    /\ cur_view = ZeroView
    /\ cur_raw_fp = 0
    /\ fps = {}
    /\ fp_to_sid = EmptyFpMap
    /\ state_perm = EmptyPermMap
    /\ view_keys = EmptyViewMap
    /\ ckpt = EmptyCkpt
    /\ ckpt_recovered = FALSE

\* Step 1: Cursor.winner (src/general_bfs_psym_view.zig:179-203)
SelectWinner ==
    /\ phase = "select"
    /\ win_p' = SelectPerm(RowOf(row_idx))
    /\ phase' = "project"
    /\ UNCHANGED <<exact_keys, row_idx, cur_view, cur_raw_fp, fps, fp_to_sid,
                   state_perm, view_keys, ckpt, ckpt_recovered>>

\* Step 2: Cursor.project + var_term128 term input (psym_view.zig:329-354, fast_fpset.zig:675)
ProjectRow ==
    /\ phase = "project"
    /\ LET r == RowOf(row_idx)
           v2_img == PermBits(win_p, r.v2)
           v3_img == ProjectFcn(win_p, r.v3)
       IN /\ cur_view' = <<v2_img, v3_img>>
          /\ cur_raw_fp' = RawWordFp(v2_img)
    /\ phase' = "admit"
    /\ UNCHANGED <<exact_keys, row_idx, win_p, fps, fp_to_sid, state_perm,
                   view_keys, ckpt, ckpt_recovered>>

\* Step 3: Admit new canonical VIEW or deduplicate revisit (general_bfs_ck_store.zig:360-377)
AdmitRow ==
    /\ phase = "admit"
    /\ LET next_idx == row_idx + 1
           next_phase == IF row_idx = Level1End THEN "level_end"
                         ELSE IF next_idx > NumRows THEN "done"
                         ELSE "select"
       IN /\ IF cur_view \in fps THEN
                 UNCHANGED <<fps, fp_to_sid, state_perm, view_keys>>
             ELSE
                 LET sid == Cardinality(fps) + 1
                 IN /\ fps' = fps \cup {cur_view}
                    /\ fp_to_sid' = [v \in fps \cup {cur_view} |->
                                        IF v = cur_view THEN sid ELSE fp_to_sid[v]]
                    /\ state_perm' = [s \in (DOMAIN state_perm) \cup {sid} |->
                                         IF s = sid THEN win_p ELSE state_perm[s]]
                    /\ view_keys' = IF exact_keys
                                    THEN [s \in (DOMAIN view_keys) \cup {sid} |->
                                             IF s = sid THEN cur_view ELSE view_keys[s]]
                                    ELSE view_keys
          /\ row_idx' = next_idx
          /\ win_p' = 0
          /\ cur_raw_fp' = 0
          /\ phase' = next_phase
    /\ UNCHANGED <<exact_keys, cur_view, ckpt, ckpt_recovered>>

\* Step 4a: Atomic checkpoint save at level boundary and continue without crash
\* (src/general_bfs_ck_ckpt_save.zig:83-108)
SaveAndContinue ==
    /\ phase = "level_end"
    /\ ckpt' = [saved |-> TRUE, row_idx |-> row_idx, fps |-> fps,
                fp_to_sid |-> fp_to_sid, state_perm |-> state_perm,
                view_keys |-> view_keys]
    /\ phase' = "select"
    /\ UNCHANGED <<exact_keys, row_idx, win_p, cur_view, cur_raw_fp, fps,
                   fp_to_sid, state_perm, view_keys, ckpt_recovered>>

\* Step 4b: Atomic checkpoint save followed by crash wiping all volatile RAM
SaveAndCrash ==
    /\ phase = "level_end"
    /\ ckpt' = [saved |-> TRUE, row_idx |-> row_idx, fps |-> fps,
                fp_to_sid |-> fp_to_sid, state_perm |-> state_perm,
                view_keys |-> view_keys]
    /\ row_idx' = 1
    /\ fps' = {}
    /\ fp_to_sid' = EmptyFpMap
    /\ state_perm' = EmptyPermMap
    /\ view_keys' = EmptyViewMap
    /\ phase' = "crashed"
    /\ UNCHANGED <<exact_keys, win_p, cur_view, cur_raw_fp, ckpt_recovered>>

\* Step 4c: Recover from durable checkpoint (general_bfs_ck_ckpt_load.zig:168-197,270-303)
RecoverFromCkpt ==
    /\ phase = "crashed"
    /\ row_idx' = ckpt.row_idx
    /\ fps' = ckpt.fps
    /\ fp_to_sid' = ckpt.fp_to_sid
    /\ state_perm' = ckpt.state_perm
    /\ view_keys' = IF BugDropExactKeysOnRecover THEN EmptyViewMap ELSE ckpt.view_keys
    /\ ckpt_recovered' = TRUE
    /\ phase' = "select"
    /\ UNCHANGED <<exact_keys, win_p, cur_view, cur_raw_fp, ckpt>>

\* Step 5: Reset for a fresh run after completion (avoids deadlock & stutter-only action)
RestartSearch ==
    /\ phase = "done"
    /\ phase' = "select"
    /\ row_idx' = 1
    /\ cur_view' = ZeroView
    /\ fps' = {}
    /\ fp_to_sid' = EmptyFpMap
    /\ state_perm' = EmptyPermMap
    /\ view_keys' = EmptyViewMap
    /\ ckpt' = EmptyCkpt
    /\ ckpt_recovered' = FALSE
    /\ UNCHANGED <<exact_keys, win_p, cur_raw_fp>>

Next ==
    \/ SelectWinner
    \/ ProjectRow
    \/ AdmitRow
    \/ SaveAndContinue
    \/ SaveAndCrash
    \/ RecoverFromCkpt
    \/ RestartSearch

\* ---- Safety Invariants (every invariant has non-vacuous obligations) ----
TypeOK ==
    /\ phase \in {"select", "project", "admit", "level_end", "crashed", "done"}
    /\ exact_keys \in BOOLEAN
    /\ row_idx \in 1..(NumRows + 1)
    /\ win_p \in 0..MaxPerm
    /\ DOMAIN fp_to_sid = fps
    /\ DOMAIN state_perm = 1..Cardinality(fps)
    /\ \A s \in DOMAIN state_perm : state_perm[s] \in Perms
    /\ \A v \in fps : fp_to_sid[v] \in DOMAIN state_perm
    /\ ckpt_recovered => ckpt.saved
    /\ ckpt.saved => (ckpt.row_idx = Level1End + 1 /\ DOMAIN ckpt.state_perm = 1..Cardinality(ckpt.fps))

\* Lifecycle consistency across BFS cursor, winner sentinel, and crash/recover boundary
PhaseConsistency ==
    /\ (phase = "select" => row_idx <= NumRows /\ win_p = 0 /\ cur_raw_fp = 0)
    /\ (phase = "project" => row_idx <= NumRows /\ win_p \in Perms /\ cur_raw_fp = 0)
    /\ (phase = "admit" => row_idx <= NumRows /\ win_p \in Perms)
    /\ (phase = "level_end" => row_idx = Level1End + 1 /\ win_p = 0 /\ cur_raw_fp = 0 /\ ~ckpt.saved /\ ~ckpt_recovered)
    /\ (phase = "crashed" => row_idx = 1 /\ fps = {} /\ view_keys = EmptyViewMap /\ cur_raw_fp = 0 /\ ckpt.saved /\ ~ckpt_recovered)
    /\ (phase = "done" => row_idx = NumRows + 1 /\ win_p = 0 /\ cur_raw_fp = 0 /\ ckpt.saved)
    /\ ((row_idx = 1 /\ phase = "select") => fps = {} /\ view_keys = EmptyViewMap /\ ~ckpt.saved /\ ~ckpt_recovered /\ cur_view = ZeroView)

\* BUG-1 guard: var_term128 never receives a zero/non-positive raw word fp
NonZeroTermFp ==
    phase = "admit" => cur_raw_fp > 0

\* Slot inverse map soundness: forward o inverse = identity on every slot
InverseMapSound ==
    phase \in {"project", "admit"} =>
        \A d \in SymDom : PermElem(win_p, InvSlot(d, win_p)) = d

\* Commit 8c78dc86 guard: checkpoint load accepts every valid winning perm 1..MaxPerm
WinnerRangeValid ==
    ckpt_recovered =>
        \A s \in DOMAIN state_perm : state_perm[s] \in 1..WinnerBound

\* BUG-2 guard: exact-keys view_keys stays in 1-to-1 sync with admitted states across recover
ExactKeysRestored ==
    (exact_keys /\ phase /= "crashed" /\ fps /= {}) =>
        /\ DOMAIN view_keys = DOMAIN state_perm
        /\ \A v \in fps : view_keys[fp_to_sid[v]] = v

\* Exact equivalence with independent TLC-order reference oracle (per-row and full BFS)
ExactViewEquivalence ==
    /\ (phase = "project" => win_p = RefWinner(row_idx))
    /\ (phase = "admit" =>
           /\ win_p = RefWinner(row_idx)
           /\ cur_view = RefCanonView(row_idx))
    /\ (phase = "done" =>
           /\ fps = RefDistinctViews
           /\ Cardinality(fps) = Cardinality(RefDistinctViews))

\* ---- Positive observations for ttla quality ----
ReachedDone == phase = "done"
ReachedRecoveredExact == phase = "done" /\ exact_keys /\ ckpt_recovered
ReachedEmptyBitsetAdmit == phase = "admit" /\ RowOf(row_idx).v2 = 0 /\ cur_raw_fp > 0
ReachedTieBreakV3 == phase = "admit" /\ row_idx = 6 /\ win_p = 2
====
