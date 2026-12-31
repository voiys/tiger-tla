---- MODULE ScopeMemoAndFilterReuse ----
\* Design proof & bug-hunt model for tiger-tla's Evaluator Memoization, Scope-Aware
\* def_cache / strict_mask, Filter Bitmap Reuse, and Recursive Lazy Function EXCEPT.
\*
\* Source correspondence (tiger-tla @ commits fd4a815c, cac411a3, 4c73b67b):
\*   - src/eval_levels.zig:122-187       (setup_scope_constants, is_scope_constant, cacheable_body)
\*   - src/eval_calls_a.zig:150-181      (def_cache, def_cache_key)
\*   - src/eval_calls_a.zig:420-588      (get_def_strict_mask, can_memo_def_entry, step_memo_user_def)
\*   - src/eval_calls_b.zig:31-77,580-611 (store_op_memo, ev_def_call_no_over)
\*   - src/eval_filter_cache.zig:99-160  (record, lookup)
\*   - src/eval_entry.zig:766-790        (check_assumptions rollback on ASSUME failure)
\*   - src/eval_setup_props.zig:498-525  (rewind_to_state scratch_op_memo invalidation)
\*   - src/eval_except_lazy.zig:225-256,518-524 & src/eval_lazy_drivers.zig:101-125
EXTENDS Naturals

CONSTANTS
    BugScopeAlias,       \* TRUE: drop scope from def_cache / strict_mask key (eval_calls_a.zig:425)
    BugImpureMemo,       \* TRUE: admit const_cacheable impure op (RandomElement) to op_memo (eval_calls_a.zig:487)
    BugErrorCache,       \* TRUE: cache partial/erroring result in op_memo instead of rejecting errors
    BugFilterCollapse,   \* TRUE: reuse 1-bit filter bitmap on relational multi-var Init (eval_filter_cache.zig:135)
    BugRecExceptAlias    \* TRUE: recursive EXCEPT binds self to overridden fn & poisons shared self.memo

\* ---- Domain definitions ----
\* Scopes: 1 = INSTANCE A (c <- 10, Helper <- StrictOp), 2 = INSTANCE B (c <- 20, Helper <- IgnoreOp)
Scopes == {1, 2}
Defs == {"d_const", "d_helper", "d_rand", "d_err", "d_state"}
Args == {"ok", "bad"}
FilterDom == {1, 2}
MemoKeys == Defs \X Scopes \X Args
None == 0
ErrSentinel == 999

\* ---- Independent Uncached Reference Evaluator Oracle (used ONLY in invariants) ----
\* Returns [status |-> "ok" | "err", val |-> Nat]
RefEval(d, sc, arg, st, seq) ==
    CASE d = "d_const"  -> [status |-> "ok",  val |-> IF sc = 1 THEN 10 ELSE 20]
      [] d = "d_helper" ->
            IF sc = 1 THEN
                IF arg = "bad"
                THEN [status |-> "err", val |-> 0]
                ELSE [status |-> "ok",  val |-> 11]
            ELSE
                \* Scope 2 ignores arg: calling with arg = "bad" MUST succeed with 20.
                [status |-> "ok", val |-> 20]
      [] d = "d_rand"   -> [status |-> "ok",  val |-> 100 + seq]
      [] d = "d_err"    -> IF arg = "bad"
                           THEN [status |-> "err", val |-> 0]
                           ELSE [status |-> "ok",  val |-> 42]
      [] OTHER          -> [status |-> "ok",  val |-> 50 + st]

RefStrictness(sc) == IF sc = 1 THEN "strict" ELSE "lazy"
RefFilterKeep(e) == e = 1
RefInitBranches(multi_var) == IF multi_var THEN 2 ELSE 1
RefRecExceptVal == 2
RefRecBaseVal == 2

\* ---- Implementation body evaluation (separate from RefEval oracle) ----
ImplEval(d, sc, arg, st, seq) ==
    CASE d = "d_const"  -> [status |-> "ok",  val |-> IF sc = 1 THEN 10 ELSE 20]
      [] d = "d_helper" ->
            IF sc = 1 THEN
                IF arg = "bad"
                THEN [status |-> "err", val |-> 0]
                ELSE [status |-> "ok",  val |-> 11]
            ELSE
                [status |-> "ok", val |-> 20]
      [] d = "d_rand"   -> [status |-> "ok",  val |-> 100 + seq]
      [] d = "d_err"    -> IF arg = "bad"
                           THEN [status |-> "err", val |-> 0]
                           ELSE [status |-> "ok",  val |-> 42]
      [] OTHER          -> [status |-> "ok",  val |-> 50 + st]

\* Bounded BFS evaluator call schedule covering all memo/scope/effect/error/state paths:
\*   0: (d_const,  1, "ok")  -> populate def_cache[1] = 10
\*   1: (d_const,  2, "ok")  -> distinct scope: must yield 20 (BugScopeAlias aliases to 10)
\*   2: (d_helper, 1, "ok")  -> miss: populate strict_mask[1]="strict" & op_memo[<<"d_helper",1,"ok">>]=11
\*   3: (d_helper, 1, "ok")  -> genuine op_memo cache hit (11)
\*   4: (d_helper, 2, "bad") -> scope 2 is lazy: must return 20 (BugScopeAlias forces "bad" -> "err")
\*   5: (d_rand,   1, "ok")  -> 1st RandomElement call (seq=1 -> 101)
\*   6: (d_rand,   1, "ok")  -> 2nd RandomElement call (seq=2 -> 102; BugImpureMemo returns stale 101)
\*   7: (d_err,    1, "bad") -> 1st erroring call (must NOT cache into op_memo)
\*   8: (d_err,    1, "bad") -> 2nd erroring call (must re-evaluate, never hit op_memo)
\*   9: (d_state,  1, "ok")  -> state-level call at cur_state=1 (51), then cur_state' = 2
\*  10: (d_state,  1, "ok")  -> state-level call at cur_state=2 (52, never cached from state 1)
CallPlan(i) ==
    CASE i = 0 -> [d |-> "d_const",  sc |-> 1, arg |-> "ok"]
      [] i = 1 -> [d |-> "d_const",  sc |-> 2, arg |-> "ok"]
      [] i = 2 -> [d |-> "d_helper", sc |-> 1, arg |-> "ok"]
      [] i = 3 -> [d |-> "d_helper", sc |-> 1, arg |-> "ok"]
      [] i = 4 -> [d |-> "d_helper", sc |-> 2, arg |-> "bad"]
      [] i = 5 -> [d |-> "d_rand",   sc |-> 1, arg |-> "ok"]
      [] i = 6 -> [d |-> "d_rand",   sc |-> 1, arg |-> "ok"]
      [] i = 7 -> [d |-> "d_err",    sc |-> 1, arg |-> "bad"]
      [] i = 8 -> [d |-> "d_err",    sc |-> 1, arg |-> "bad"]
      [] i = 9 -> [d |-> "d_state",  sc |-> 1, arg |-> "ok"]
      [] OTHER -> [d |-> "d_state",  sc |-> 1, arg |-> "ok"]

VARIABLES
    phase,           \* "assume" | "init" | "eval" | "rec" | "done"
    \* ---- Filter bitmap reuse (eval_filter_cache.zig:99-160, eval_entry.zig:766-790) ----
    assume_status,   \* "pending" | "recorded" | "failed" | "passed"
    filter_bits,     \* [e \in FilterDom -> BOOLEAN]
    init_multi_var,  \* FALSE (1-var Init) | TRUE (multi-var relational Init)
    init_branches,   \* branches emitted during Init enumeration
    init_reused,     \* TRUE iff Init reused recorded filter_bits
    \* ---- Scope-aware def_cache, strict_mask, op_memo, scratch rewind ----
    cur_state,       \* current BFS state id (1 or 2)
    sample_seq,      \* implementation RNG counter (increments only on actual d_rand eval)
    expected_seq,    \* oracle RNG counter (increments on every d_rand call)
    def_cache,       \* [sc \in Scopes -> None | 10 | 20]
    strict_mask,     \* [k \in {0, 1, 2} -> "unknown" | "strict" | "lazy"]
    op_memo,         \* [k \in MemoKeys -> None | Nat | ErrSentinel]
    scratch_gen,     \* 0 (frozen) | 1 (active scratch scope)
    scratch_memo,    \* None | 77
    scratch_done,    \* TRUE after scratch alloc+rewind completed
    call_idx,        \* 0..11 progress through CallPlan
    last_d,          \* "none" | Defs
    last_sc,         \* Scopes
    last_arg,        \* Args
    last_st,         \* state id at which last call executed
    last_status,     \* "none" | "ok" | "err"
    last_val,        \* Nat returned by last call
    last_hit,        \* TRUE iff last call served from op_memo or def_cache
    \* ---- Recursive lazy function EXCEPT & self.memo ----
    rec_memo_2,      \* None | 2 | 11 (cached self.memo[(h, 2)])
    rec_except_res,  \* None | 2 | 11 (result of [f EXCEPT ![1] = 10][2])
    rec_base_res     \* None | 2 | 11 (result of unmodified f[2])

vars == <<phase, assume_status, filter_bits, init_multi_var, init_branches, init_reused,
          cur_state, sample_seq, expected_seq, def_cache, strict_mask, op_memo,
          scratch_gen, scratch_memo, scratch_done, call_idx,
          last_d, last_sc, last_arg, last_st, last_status, last_val, last_hit,
          rec_memo_2, rec_except_res, rec_base_res>>

Init ==
    /\ phase = "assume"
    /\ assume_status = "pending"
    /\ filter_bits = [e \in FilterDom |-> FALSE]
    /\ init_multi_var \in {FALSE, TRUE}
    /\ init_branches = 0
    /\ init_reused = FALSE
    /\ cur_state = 1
    /\ sample_seq = 0
    /\ expected_seq = 0
    /\ def_cache = [sc \in Scopes |-> None]
    /\ strict_mask = [k \in {0, 1, 2} |-> "unknown"]
    /\ op_memo = [k \in MemoKeys |-> None]
    /\ scratch_gen = 0
    /\ scratch_memo = None
    /\ scratch_done = FALSE
    /\ call_idx = 0
    /\ last_d = "none"
    /\ last_sc = 1
    /\ last_arg = "ok"
    /\ last_st = 1
    /\ last_status = "none"
    /\ last_val = 0
    /\ last_hit = FALSE
    /\ rec_memo_2 = None
    /\ rec_except_res = None
    /\ rec_base_res = None

\* ---- Phase 1: ASSUME filter recording & failure rollback ----
\* Models eval_filter_cache.zig:99-133
AssumeRecord ==
    /\ assume_status = "pending"
    /\ assume_status' = "recorded"
    /\ filter_bits' = [e \in FilterDom |-> e = 1]
    /\ UNCHANGED <<phase, init_multi_var, init_branches, init_reused,
                   cur_state, sample_seq, expected_seq, def_cache, strict_mask, op_memo,
                   scratch_gen, scratch_memo, scratch_done, call_idx,
                   last_d, last_sc, last_arg, last_st, last_status, last_val, last_hit,
                   rec_memo_2, rec_except_res, rec_base_res>>

\* Models eval_entry.zig:766-772: failed ASSUME clears recorded selection_bits
AssumeFailRollback ==
    /\ assume_status = "recorded"
    /\ assume_status' = "failed"
    /\ filter_bits' = [e \in FilterDom |-> FALSE]
    /\ phase' = "init"
    /\ UNCHANGED <<init_multi_var, init_branches, init_reused,
                   cur_state, sample_seq, expected_seq, def_cache, strict_mask, op_memo,
                   scratch_gen, scratch_memo, scratch_done, call_idx,
                   last_d, last_sc, last_arg, last_st, last_status, last_val, last_hit,
                   rec_memo_2, rec_except_res, rec_base_res>>

AssumePass ==
    /\ assume_status = "recorded"
    /\ assume_status' = "passed"
    /\ phase' = "init"
    /\ UNCHANGED <<filter_bits, init_multi_var, init_branches, init_reused,
                   cur_state, sample_seq, expected_seq, def_cache, strict_mask, op_memo,
                   scratch_gen, scratch_memo, scratch_done, call_idx,
                   last_d, last_sc, last_arg, last_st, last_status, last_val, last_hit,
                   rec_memo_2, rec_except_res, rec_base_res>>

\* ---- Phase 2: Init enumeration with filter bitmap reuse ----
\* Models eval_filter_cache.zig:135-160 & eval_drivers.zig:278-281
InitEnumerate ==
    /\ phase = "init"
    /\ LET can_reuse ==
               /\ assume_status = "passed"
               /\ IF init_multi_var THEN BugFilterCollapse ELSE TRUE
           emitted ==
               IF can_reuse
               THEN (IF filter_bits[1] THEN 1 ELSE 0) + (IF filter_bits[2] THEN 1 ELSE 0)
               ELSE IF init_multi_var THEN 2 ELSE 1
       IN /\ init_reused' = can_reuse
          /\ init_branches' = emitted
          /\ phase' = "eval"
    /\ UNCHANGED <<assume_status, filter_bits, init_multi_var,
                   cur_state, sample_seq, expected_seq, def_cache, strict_mask, op_memo,
                   scratch_gen, scratch_memo, scratch_done, call_idx,
                   last_d, last_sc, last_arg, last_st, last_status, last_val, last_hit,
                   rec_memo_2, rec_except_res, rec_base_res>>

\* ---- Phase 3: Scoped def_cache, strict_mask, op_memo, scratch scope rewind ----
EvalCallStep ==
    /\ phase = "eval"
    /\ call_idx <= 10
    /\ LET req == CallPlan(call_idx)
           d == req.d
           sc == req.sc
           arg == req.arg
           st == cur_state
           next_seq == IF d = "d_rand" THEN expected_seq + 1 ELSE expected_seq
           ev == ImplEval(d, sc, arg, st, sample_seq + 1)
           dc_key == IF BugScopeAlias THEN 1 ELSE sc
           sm_key == IF BugScopeAlias THEN 0 ELSE sc
           dc_hit == (d = "d_const") /\ (def_cache[dc_key] # None)
           known_sm == strict_mask[sm_key]
           calc_sm == IF sc = 1 THEN "strict" ELSE "lazy"
           eff_sm == IF known_sm # "unknown" THEN known_sm ELSE calc_sm
           eager_bad == (d = "d_helper") /\ (eff_sm = "strict") /\ (arg = "bad")
           memo_val == op_memo[<<d, sc, arg>>]
           memo_hit == (memo_val # None)
           res_status ==
               IF dc_hit THEN "ok"
               ELSE IF eager_bad THEN "err"
               ELSE IF memo_hit THEN (IF memo_val = ErrSentinel THEN "err" ELSE "ok")
               ELSE ev.status
           res_val ==
               IF dc_hit THEN def_cache[dc_key]
               ELSE IF eager_bad THEN 0
               ELSE IF memo_hit THEN (IF memo_val = ErrSentinel THEN 0 ELSE memo_val)
               ELSE ev.val
           admit_memo ==
               CASE d = "d_helper" -> (res_status = "ok")
                 [] d = "d_rand"   -> BugImpureMemo
                 [] d = "d_err"    -> BugErrorCache
                 [] OTHER          -> FALSE
       IN /\ expected_seq' = next_seq
          /\ sample_seq' = IF (d = "d_rand" /\ ~memo_hit) THEN sample_seq + 1 ELSE sample_seq
          /\ def_cache' =
               IF d = "d_const"
               THEN [def_cache EXCEPT ![dc_key] = res_val]
               ELSE def_cache
          /\ strict_mask' =
               IF d = "d_helper"
               THEN [strict_mask EXCEPT ![sm_key] = calc_sm]
               ELSE strict_mask
          /\ op_memo' =
               IF admit_memo
               THEN [op_memo EXCEPT ![<<d, sc, arg>>] =
                        IF res_status = "err" THEN ErrSentinel ELSE res_val]
               ELSE op_memo
          /\ cur_state' = IF call_idx = 9 THEN 2 ELSE cur_state
          /\ call_idx' = call_idx + 1
          /\ last_d' = d
          /\ last_sc' = sc
          /\ last_arg' = arg
          /\ last_st' = st
          /\ last_status' = res_status
          /\ last_val' = res_val
          /\ last_hit' = (dc_hit \/ memo_hit)
    /\ UNCHANGED <<phase, assume_status, filter_bits, init_multi_var, init_branches, init_reused,
                   scratch_gen, scratch_memo, scratch_done,
                   rec_memo_2, rec_except_res, rec_base_res>>

\* Models scratch scope allocation + scratch_op_memo store (eval_calls_b.zig:70)
ScratchAlloc ==
    /\ phase = "eval"
    /\ scratch_gen = 0
    /\ ~scratch_done
    /\ scratch_gen' = 1
    /\ scratch_memo' = 77
    /\ UNCHANGED <<phase, assume_status, filter_bits, init_multi_var, init_branches, init_reused,
                   cur_state, sample_seq, expected_seq, def_cache, strict_mask, op_memo,
                   scratch_done, call_idx,
                   last_d, last_sc, last_arg, last_st, last_status, last_val, last_hit,
                   rec_memo_2, rec_except_res, rec_base_res>>

\* Models rewind_to_state clearing scratch_op_memo (eval_setup_props.zig:498-525)
ScratchRewind ==
    /\ scratch_gen = 1
    /\ scratch_gen' = 0
    /\ scratch_memo' = None
    /\ scratch_done' = TRUE
    /\ UNCHANGED <<phase, assume_status, filter_bits, init_multi_var, init_branches, init_reused,
                   cur_state, sample_seq, expected_seq, def_cache, strict_mask, op_memo,
                   call_idx,
                   last_d, last_sc, last_arg, last_st, last_status, last_val, last_hit,
                   rec_memo_2, rec_except_res, rec_base_res>>

FinishEval ==
    /\ phase = "eval"
    /\ call_idx = 11
    /\ scratch_done
    /\ phase' = "rec"
    /\ UNCHANGED <<assume_status, filter_bits, init_multi_var, init_branches, init_reused,
                   cur_state, sample_seq, expected_seq, def_cache, strict_mask, op_memo,
                   scratch_gen, scratch_memo, scratch_done, call_idx,
                   last_d, last_sc, last_arg, last_st, last_status, last_val, last_hit,
                   rec_memo_2, rec_except_res, rec_base_res>>

\* ---- Phase 4: Recursive lazy function EXCEPT & self.memo ----
\* Models eval_except_lazy.zig:225-256,518-524 & eval_lazy_drivers.zig:101-125
EvalRecExcept ==
    /\ phase = "rec"
    /\ rec_except_res = None
    /\ LET v == IF BugRecExceptAlias THEN 11 ELSE 2
       IN /\ rec_except_res' = v
          /\ rec_memo_2' = v
    /\ UNCHANGED <<phase, assume_status, filter_bits, init_multi_var, init_branches, init_reused,
                   cur_state, sample_seq, expected_seq, def_cache, strict_mask, op_memo,
                   scratch_gen, scratch_memo, scratch_done, call_idx,
                   last_d, last_sc, last_arg, last_st, last_status, last_val, last_hit,
                   rec_base_res>>

EvalRecBase ==
    /\ phase = "rec"
    /\ rec_except_res # None
    /\ rec_base_res' = rec_memo_2
    /\ phase' = "done"
    /\ UNCHANGED <<assume_status, filter_bits, init_multi_var, init_branches, init_reused,
                   cur_state, sample_seq, expected_seq, def_cache, strict_mask, op_memo,
                   scratch_gen, scratch_memo, scratch_done, call_idx,
                   last_d, last_sc, last_arg, last_st, last_status, last_val, last_hit,
                   rec_memo_2, rec_except_res>>

\* Non-stuttering cycle reset to fresh check episode (preserves CHECK_DEADLOCK TRUE & non-stutter quality)
ResetEpisode ==
    /\ phase = "done"
    /\ phase' = "assume"
    /\ assume_status' = "pending"
    /\ filter_bits' = [e \in FilterDom |-> FALSE]
    /\ init_branches' = 0
    /\ init_reused' = FALSE
    /\ cur_state' = 1
    /\ sample_seq' = 0
    /\ expected_seq' = 0
    /\ def_cache' = [sc \in Scopes |-> None]
    /\ strict_mask' = [k \in {0, 1, 2} |-> "unknown"]
    /\ op_memo' = [k \in MemoKeys |-> None]
    /\ UNCHANGED <<init_multi_var, scratch_gen, scratch_memo, last_sc, last_arg, last_hit>>
    /\ scratch_done' = FALSE
    /\ call_idx' = 0
    /\ last_d' = "none"
    /\ last_st' = 1
    /\ last_status' = "none"
    /\ last_val' = 0
    /\ rec_memo_2' = None
    /\ rec_except_res' = None
    /\ rec_base_res' = None

Next ==
    \/ AssumeRecord
    \/ AssumeFailRollback
    \/ AssumePass
    \/ InitEnumerate
    \/ EvalCallStep
    \/ ScratchAlloc
    \/ ScratchRewind
    \/ FinishEval
    \/ EvalRecExcept
    \/ EvalRecBase
    \/ ResetEpisode

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* ---- Liveness Property ----
EventualCompletion == []<>(phase = "done")

\* ---- Safety Invariants (all verified non-vacuous by ttla quality) ----
TypeOK ==
    /\ phase \in {"assume", "init", "eval", "rec", "done"}
    /\ assume_status \in {"pending", "recorded", "failed", "passed"}
    /\ filter_bits \in [FilterDom -> BOOLEAN]
    /\ init_multi_var \in BOOLEAN
    /\ init_branches \in 0..4
    /\ init_reused \in BOOLEAN
    /\ cur_state \in {1, 2}
    /\ sample_seq \in 0..2
    /\ expected_seq \in 0..2
    /\ def_cache \in [Scopes -> {None, 10, 20}]
    /\ strict_mask \in [{0, 1, 2} -> {"unknown", "strict", "lazy"}]
    /\ op_memo \in [MemoKeys -> {None, 11, 20, 42, 101, 102, ErrSentinel}]
    /\ scratch_gen \in {0, 1}
    /\ scratch_memo \in {None, 77}
    /\ scratch_done \in BOOLEAN
    /\ call_idx \in 0..11
    /\ last_d \in {"none"} \cup Defs
    /\ last_sc \in Scopes
    /\ last_arg \in Args
    /\ last_st \in {1, 2}
    /\ last_status \in {"none", "ok", "err"}
    /\ last_val \in 0..105
    /\ last_hit \in BOOLEAN
    /\ rec_memo_2 \in {None, 2, 11}
    /\ rec_except_res \in {None, 2, 11}
    /\ rec_base_res \in {None, 2, 11}
    /\ (phase = "eval" => call_idx \in 0..11 /\ cur_state \in {1, 2})

DefCacheMatchesOracle ==
    \A sc \in Scopes :
        def_cache[sc] # None =>
            def_cache[sc] = RefEval("d_const", sc, "ok", 1, 0).val

StrictMaskMatchesScope ==
    /\ strict_mask[0] = "unknown"
    /\ \A sc \in Scopes :
           strict_mask[sc] # "unknown" =>
               strict_mask[sc] = RefStrictness(sc)

OpMemoPureAndSound ==
    \A k \in MemoKeys :
        op_memo[k] # None =>
            /\ k[1] = "d_helper"
            /\ op_memo[k] # ErrSentinel
            /\ RefEval(k[1], k[2], k[3], 1, 0).status = "ok"
            /\ op_memo[k] = RefEval(k[1], k[2], k[3], 1, 0).val

LastCallMatchesOracle ==
    (last_d # "none") =>
        LET ref == RefEval(last_d, last_sc, last_arg, last_st, expected_seq)
        IN /\ last_status = ref.status
           /\ last_val = ref.val
           /\ sample_seq = expected_seq
           /\ (last_d \in {"d_rand", "d_err", "d_state"} => ~last_hit)
           /\ (call_idx = 4 => last_hit)

ScratchCleanAfterRewind ==
    /\ (scratch_gen = 0 => scratch_memo = None)
    /\ (scratch_gen = 1 => scratch_memo = 77)

InitBranchEquivalence ==
    /\ (phase = "assume" => assume_status \in {"pending", "recorded"})
    /\ (phase # "assume" => assume_status \in {"failed", "passed"})
    /\ (assume_status = "failed" => \A e \in FilterDom : ~filter_bits[e])
    /\ (assume_status \in {"recorded", "passed"} =>
            \A e \in FilterDom : filter_bits[e] = RefFilterKeep(e))
    /\ (phase \in {"eval", "rec", "done"} =>
            init_branches = RefInitBranches(init_multi_var))
    /\ (phase \in {"eval", "rec", "done"} /\ assume_status = "passed" /\ ~init_multi_var => init_reused)

RecExceptSoundness ==
    /\ (phase = "eval" => rec_except_res = None /\ rec_base_res = None)
    /\ (phase = "rec" => rec_base_res = None)
    /\ (rec_memo_2 # None => rec_memo_2 = RefRecBaseVal)
    /\ (rec_except_res # None => rec_except_res = RefRecExceptVal)
    /\ (rec_base_res # None => rec_base_res = RefRecBaseVal)

CachesPopulatedAtDone ==
    phase = "done" =>
        /\ def_cache[1] = 10
        /\ def_cache[2] = 20
        /\ strict_mask[1] = "strict"
        /\ strict_mask[2] = "lazy"
        /\ op_memo[<<"d_helper", 1, "ok">>] = 11
        /\ cur_state = 2
        /\ last_d = "d_state"
        /\ last_val = 52
        /\ scratch_done
        /\ rec_memo_2 = RefRecBaseVal
        /\ rec_except_res = RefRecExceptVal
        /\ rec_base_res = RefRecBaseVal

CleanAtAssumePending ==
    (phase = "assume" /\ assume_status = "pending") =>
        /\ \A e \in FilterDom : ~filter_bits[e]
        /\ init_branches = 0
        /\ ~init_reused
        /\ cur_state = 1
        /\ sample_seq = 0
        /\ expected_seq = 0
        /\ \A sc \in Scopes : def_cache[sc] = None
        /\ \A k \in {0, 1, 2} : strict_mask[k] = "unknown"
        /\ \A k \in MemoKeys : op_memo[k] = None
        /\ scratch_gen = 0
        /\ scratch_memo = None
        /\ ~scratch_done
        /\ call_idx = 0
        /\ last_d = "none"
        /\ last_sc = 1
        /\ last_arg = "ok"
        /\ last_st = 1
        /\ last_status = "none"
        /\ last_val = 0
        /\ ~last_hit
        /\ rec_memo_2 = None
        /\ rec_except_res = None
        /\ rec_base_res = None

\* ---- Reachability Observations (anti-theater witnesses for ttla quality) ----
ObsOpMemoHit == last_d = "d_helper" /\ last_hit
ObsScratchRewound == scratch_done /\ scratch_gen = 0
ObsFilterReused == init_reused
ObsAssumeFailedCleared == assume_status = "failed" /\ ~filter_bits[1]
ObsRecExceptDone == rec_except_res = RefRecExceptVal /\ rec_base_res = RefRecBaseVal
ObsCompleted == phase = "done"

====
