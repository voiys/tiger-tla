---- MODULE LivenessCacheProtocol ----
\* Design proof for tiger-tla's liveness & refinement caching subsystem:
\* - Certified raw-emission ENABLED <<Next>>_v (src/pipeline_live_enabled_opt.zig:16-166)
\* - Projected ENABLED cache & read_cur_mask (src/pipeline_live_enabled_opt.zig:168-272,
\*   src/general_ir_comp_pure.zig:94-145,336-348, src/pipeline_live_ctx.zig:254-279,380-393)
\* - Implied-action / endpoint refinement cache (src/general_ir_packed_fold.zig:94-200,
\*   src/general_ir_vm_call.zig:210-290, src/general_bfs_refinement_cache.zig:44-339)
\* - Borrowed CSR virtual stutters & Lean UFSCC singleton-SCC acceptance / Streett refinement
\*   (src/liveness.zig:326-395, src/liveness_ufscc.zig:162-238, src/liveness_ufscc_accept.zig:32-138)
EXTENDS Naturals, FiniteSets

CONSTANTS
    AllowFallback,        \* TRUE: allow BFS Evidence failure/fallback & packed ENABLED fallback
    InjectPartialErr,     \* TRUE: include an implied-action partial eval error on a non-keyed path
    BugStaleProj,         \* NEGATIVE CONTROL: drop variable y from ENABLED Projection key
    BugMissingEqVar,      \* NEGATIVE CONTROL: drop eq_cur_nxt_var variable y from imp_memo key
    BugWrongSingletonWf,  \* NEGATIVE CONTROL: skip action-level Streett refinement on singleton SCC
    BugCacheError         \* NEGATIVE CONTROL: allow caching an eval error or bad Evidence publish

\* ---- Concrete 5-state graph with 3 state variables (x, y, z) ----
\* Variable z is genuinely independent of FairAct and Prop (so valid projections drop z
\* and achieve real cache hits between s=1 & s=5 and between edges e=1 & e=6!).
\* Variable y IS read by FairAct (guard) and by Prop (via eq_cur_nxt_var: y' = y):
\*   s=1: (x=0, y=0, z=0) -- raw Next emits e=1 (1->2, in_model) and e=2 (1->3, CONSTRAINT-cut!)
\*   s=2: (x=1, y=0, z=0) -- raw Next emits e=3 (2->3, in_model)
\*   s=3: (x=0, y=1, z=0) -- raw Next emits e=4 (3->4, x: 0->1, y: 1->2 => violates y'=y!)
\*   s=4: (x=1, y=2, z=0) -- singleton SCC {4} with real self-loop "act" + borrowed virtual "stutter"
\*   s=5: (x=0, y=0, z=1) -- same (x=0, y=0) as s=1, different z=1! Emits e=6 (5->2, same (x,y) as e=1)
States == 1..5
Sccs == {"main", "single"}

XOf(s) == IF s \in {1, 3, 5} THEN 0 ELSE 1
YOf(s) == CASE s \in {1, 2, 5} -> 0 [] s = 3 -> 1 [] OTHER -> 2
ZOf(s) == IF s = 5 THEN 1 ELSE 0

\* Raw Next transitions (before CONSTRAINT filtering), indexed by edge id 1..6:
\*   e=1: 1 -> 2 (in_model=TRUE,  x: 0->1, y: 0->0 => y'=y holds)
\*   e=2: 1 -> 3 (in_model=FALSE, cut by CONSTRAINT; still witnesses ENABLED<<Next>>_v at s=1!)
\*   e=3: 2 -> 3 (in_model=TRUE,  x: 1->0, y: 0->1)
\*   e=4: 3 -> 4 (in_model=TRUE,  x: 0->1, y: 1->2 => SAME x: 0->1 as e=1, y'=y FAILS / errors!)
\*   e=5: 4 -> 4 (in_model=TRUE,  real self-loop "act" on singleton SCC {4}, does NOT change v)
\*   e=6: 5 -> 2 (in_model=TRUE,  x: 0->1, y: 0->0, z: 1->0 => genuine imp_memo hit with e=1!)
EdgeIds == 1..6
EdgeOf(e) ==
    CASE e = 1 -> [src |-> 1, dst |-> 2, in_model |-> TRUE,  act |-> "step"]
      [] e = 2 -> [src |-> 1, dst |-> 3, in_model |-> FALSE, act |-> "step"]
      [] e = 3 -> [src |-> 2, dst |-> 3, in_model |-> TRUE,  act |-> "step"]
      [] e = 4 -> [src |-> 3, dst |-> 4, in_model |-> TRUE,  act |-> "step"]
      [] e = 5 -> [src |-> 4, dst |-> 4, in_model |-> TRUE,  act |-> "act"]
      [] OTHER -> [src |-> 5, dst |-> 2, in_model |-> TRUE,  act |-> "step"]

EdgeChangesV(e) ==
    LET ed == EdgeOf(e)
        s == ed.src
        t == ed.dst
    IN XOf(t) /= XOf(s) \/ YOf(t) /= YOf(s) \/ ZOf(t) /= ZOf(s)

\* ---- Exact Uncached Reference Oracles ----

\* Exact ENABLED <<Next>>_<<x,y,z>>: TRUE iff some raw Next transition changes x, y, or z
\* (raw witnesses precede CONSTRAINT filtering: src/pipeline_live_enabled_opt.zig:1)
ExactEnabledNext(s) ==
    \E e \in EdgeIds : EdgeOf(e).src = s /\ EdgeChangesV(e)

\* Exact ENABLED <<FairAct>>_<<x,y,z>> for a fairness action with UNCHANGED z (safe to drop z!)
\* depending on BOTH x and y: enabled iff x = 0 /\ y = 1 (TRUE at s=3, FALSE at s=1 and s=5!)
ExactEnabledFair(s) == XOf(s) = 0 /\ YOf(s) = 1

\* Exact Implied Action Prop == [][(x = 0 /\ x' = 1) => (y' = y)]_<<x,y>> (z is unread!)
\* When InjectPartialErr is TRUE, e=4 (x: 0->1, y: 1->2) triggers a partial eval error "err"
\* (modeling y'=y \/ (1 \div 0 = 0) where short-circuit passed on e=1 and must error on e=4!).
ExactImpEval(e) ==
    LET ed == EdgeOf(e)
        s == ed.src
        t == ed.dst
    IN IF XOf(s) = 0 /\ XOf(t) = 1 THEN
           IF YOf(t) = YOf(s) THEN "ok_t"
           ELSE IF InjectPartialErr THEN "err" ELSE "ok_f"
       ELSE "ok_t"

\* Exact SCC acceptance oracle for two SCCs (one rejecting, one accepting):
\* - "main" ({1, 3}): FairAct IS enabled at s=3 (ExactEnabledFair(3) = TRUE) and never taken,
\*   so WF_v(FairAct) rejects "main" (ExactSccAccept("main") = FALSE)!
\* - "single" ({4}): has TWO self-loops in borrowed CSR: real edge "act" (violates Streett ea_a)
\*   and virtual "stutter" (satisfies Streett ea_a). Because ~ExactEnabledNext(4) and
\*   ~ExactEnabledFair(4) and the virtual stutter survives action-level Streett refinement
\*   (src/liveness_ufscc_accept.zig:81-137), singleton {4} MUST accept (TRUE)!
ExactSccAccept(c) ==
    IF c = "main" THEN
        (\A s \in {1, 3} : ~ExactEnabledFair(s)) /\ (\E s \in {1, 3} : ExactEnabledNext(s))
    ELSE
        ~ExactEnabledNext(4) /\ ~ExactEnabledFair(4)

ExactLiveOracle == ExactSccAccept("main") \/ ExactSccAccept("single")

\* ---- Fixed-Arity Projected Cache Keys (Clean masks only z; Bugs also zero out y) ----

\* Implied-action projection key (src/general_ir_packed_fold.zig:94-200,
\* src/general_bfs_refinement_cache.zig:25-39 fixed-width word key with zeroed omitted slots)
ImpKey(e) ==
    LET ed == EdgeOf(e)
        s == ed.src
        t == ed.dst
    IN IF BugMissingEqVar
       THEN <<XOf(s), 0, XOf(t), 0>>
       ELSE <<XOf(s), YOf(s), XOf(t), YOf(t)>>

\* Projected ENABLED key (src/pipeline_live_enabled_opt.zig:215-251, general_ir_comp_pure.zig:336-348)
ProjKey(s) ==
    <<XOf(s), IF BugStaleProj THEN 0 ELSE YOf(s)>>

ImpKeys == {ImpKey(e) : e \in EdgeIds}
ProjKeys == {ProjKey(s) : s \in States}

\* ---- Protocol State ----

VARIABLES
    phase,             \* "bfs" | "enabled" | "ufscc" | "done"
    edges_done,        \* SUBSET EdgeIds emitted in BFS
    ev_bits,           \* [States -> BOOLEAN] certified ENABLED <<Next>>_v bitmap (Evidence.words)
    ev_failed,         \* BOOLEAN: Evidence.failed (restart / non-scalar / fallback)
    ev_published,      \* BOOLEAN: Evidence.published (pipeline_live_enabled_opt.zig:97)
    imp_memo,          \* [ImpKeys -> {"none", "ok_t", "ok_f", "err"}] (eval_imp_packed_memo)
    imp_checked,       \* [EdgeIds -> {"none", "ok_t", "ok_f", "err"}]
    en_next,           \* [States -> {"none", "T", "F"}] resolved ENABLED <<Next>>_v
    en_fair,           \* [States -> {"none", "T", "F"}] resolved ENABLED <<FairAct>>_v
    proj_cache,        \* [ProjKeys -> {"none", "T", "F", "err"}] (Projection.entries)
    partial_fallback,  \* BOOLEAN: packed ENABLED returned null and fell back to exact AST
    scc_done,          \* SUBSET Sccs closed by UFSCC
    scc_accept,        \* [Sccs -> BOOLEAN] acceptance result per SCC
    singleton_refined, \* BOOLEAN: Visitor.refine executed on singleton {4}
    live_verdict       \* "none" | "violated" | "satisfied"

vars == <<phase, edges_done, ev_bits, ev_failed, ev_published,
          imp_memo, imp_checked,
          en_next, en_fair, proj_cache, partial_fallback,
          scc_done, scc_accept, singleton_refined, live_verdict>>

BoolToSym(b) == IF b THEN "T" ELSE "F"
SymToBool(v) == v = "T"

\* ---- Initial State ----

Init ==
    /\ phase = "bfs"
    /\ edges_done = {}
    /\ ev_bits = [s \in States |-> FALSE]
    /\ ev_failed = FALSE
    /\ ev_published = FALSE
    /\ imp_memo = [k \in ImpKeys |-> "none"]
    /\ imp_checked = [e \in EdgeIds |-> "none"]
    /\ en_next = [s \in States |-> "none"]
    /\ en_fair = [s \in States |-> "none"]
    /\ proj_cache = [k \in ProjKeys |-> "none"]
    /\ partial_fallback = FALSE
    /\ scc_done = {}
    /\ scc_accept = [c \in Sccs |-> FALSE]
    /\ singleton_refined = FALSE
    /\ live_verdict = "none"

\* ---- Phase 1: BFS Raw Emission, Evidence Observation & Implied-Action Caching ----

\* src/general_bfs_ck_expand.zig:507, src/general_bfs_ck_packed_serial.zig:290,
\* src/general_ir_vm_call.zig:210-285, src/general_ir_packed_fold.zig:94-200
BfsEmitRaw(e) ==
    /\ phase = "bfs"
    /\ e \notin edges_done
    /\ LET ed == EdgeOf(e)
           s == ed.src
           k == ImpKey(e)
           cached == imp_memo[k]
           eval_res == ExactImpEval(e)
           \* Cache hit returns cached verdict without re-evaluating (eval_imp_packed_memo:256)
           observed == IF cached /= "none" THEN cached ELSE eval_res
           \* Only store successful Boolean results; BugCacheError wrongly caches errors
           next_memo ==
               IF cached /= "none" THEN imp_memo
               ELSE IF eval_res \in {"ok_t", "ok_f"} THEN [imp_memo EXCEPT ![k] = eval_res]
               ELSE IF BugCacheError THEN [imp_memo EXCEPT ![k] = "err"]
               ELSE imp_memo
       IN /\ edges_done' = edges_done \cup {e}
          \* Raw witness observes BEFORE constraint filtering (even when ed.in_model = FALSE!)
          /\ ev_bits' = IF EdgeChangesV(e) THEN [ev_bits EXCEPT ![s] = TRUE] ELSE ev_bits
          /\ imp_memo' = next_memo
          /\ imp_checked' = [imp_checked EXCEPT ![e] = observed]
    /\ UNCHANGED <<phase, ev_failed, ev_published, en_next, en_fair, proj_cache,
                   partial_fallback, scc_done, scc_accept, singleton_refined, live_verdict>>

\* src/general_bfs_ck_store.zig:571, src/pipeline_live_enabled_opt.zig:139,165
\* Models packed restart / non-scalar leaf causing Evidence.failed = TRUE.
BfsEvidenceFail ==
    /\ phase = "bfs"
    /\ AllowFallback
    /\ ~ev_failed
    /\ edges_done /= {}
    /\ ev_failed' = TRUE
    /\ UNCHANGED <<phase, edges_done, ev_bits, ev_published, imp_memo, imp_checked,
                   en_next, en_fair, proj_cache, partial_fallback, scc_done,
                   scc_accept, singleton_refined, live_verdict>>

\* src/pipeline_live_enabled_opt.zig:97-105, src/pipeline_search.zig:385
\* Publishes Evidence only if BFS completed cleanly without Evidence.failed (unless BugCacheError).
BfsPublishAndAdvance ==
    /\ phase = "bfs"
    /\ edges_done = EdgeIds
    /\ phase' = "enabled"
    /\ ev_published' = IF BugCacheError THEN TRUE ELSE ~ev_failed
    /\ UNCHANGED <<edges_done, ev_bits, ev_failed, imp_memo, imp_checked,
                   en_next, en_fair, proj_cache, partial_fallback, scc_done,
                   scc_accept, singleton_refined, live_verdict>>

\* ---- Phase 2: Certified LiveBits + Projected ENABLED Evaluation ----

\* src/pipeline_live_morsels.zig:625-633, src/liveness_checker.zig:404
\* Resolves ENABLED <<Next>>_v from published Evidence bits, or exact eval if unpublished.
ResolveEnabledNext(s) ==
    /\ phase = "enabled"
    /\ en_next[s] = "none"
    /\ LET ans == IF ev_published THEN ev_bits[s] ELSE ExactEnabledNext(s)
       IN en_next' = [en_next EXCEPT ![s] = BoolToSym(ans)]
    /\ UNCHANGED <<phase, edges_done, ev_bits, ev_failed, ev_published, imp_memo, imp_checked,
                   en_fair, proj_cache, partial_fallback, scc_done, scc_accept,
                   singleton_refined, live_verdict>>

\* src/pipeline_live_enabled_opt.zig:215-251, src/pipeline_live_ctx.zig:254-279,380-393
\* Resolves ENABLED <<FairAct>>_v through Projection cache keyed by ProjKey(s).
ResolveEnabledFair(s) ==
    /\ phase = "enabled"
    /\ en_fair[s] = "none"
    /\ LET k == ProjKey(s)
           cached == proj_cache[k]
           exact == BoolToSym(ExactEnabledFair(s))
           ans == IF cached /= "none" THEN cached ELSE exact
       IN /\ en_fair' = [en_fair EXCEPT ![s] = ans]
          /\ proj_cache' = IF cached /= "none" THEN proj_cache ELSE [proj_cache EXCEPT ![k] = exact]
    /\ UNCHANGED <<phase, edges_done, ev_bits, ev_failed, ev_published, imp_memo, imp_checked,
                   en_next, partial_fallback, scc_done, scc_accept,
                   singleton_refined, live_verdict>>

\* src/pipeline_live_morsels.zig:101-130,305-315, src/pipeline_live_ctx.zig:267-279
\* Packed ENABLED returns null (partial LiveBits miss) -> falls back to exact row eval without corrupting cache.
ResolveEnabledFairFallback(s) ==
    /\ phase = "enabled"
    /\ AllowFallback
    /\ ~partial_fallback
    /\ en_fair[s] = "none"
    /\ proj_cache[ProjKey(s)] = "none"
    /\ en_fair' = [en_fair EXCEPT ![s] = BoolToSym(ExactEnabledFair(s))]
    /\ partial_fallback' = TRUE
    /\ UNCHANGED <<phase, edges_done, ev_bits, ev_failed, ev_published, imp_memo, imp_checked,
                   en_next, proj_cache, scc_done, scc_accept,
                   singleton_refined, live_verdict>>

FinishEnabledPhase ==
    /\ phase = "enabled"
    /\ \A s \in States : en_next[s] /= "none" /\ en_fair[s] /= "none"
    /\ phase' = "ufscc"
    /\ UNCHANGED <<edges_done, ev_bits, ev_failed, ev_published, imp_memo, imp_checked,
                   en_next, en_fair, proj_cache, partial_fallback, scc_done, scc_accept,
                   singleton_refined, live_verdict>>

\* ---- Phase 3: Borrowed CSR + Lean UFSCC Claimed-Ring Acceptance ----

\* src/liveness_ufscc.zig:178-238, src/liveness_ufscc_accept.zig:39-79
UfsccCheckMain ==
    /\ phase = "ufscc"
    /\ "main" \notin scc_done
    /\ LET acc == (\A s \in {1, 3} : ~SymToBool(en_fair[s]))
                  /\ (\E s \in {1, 3} : SymToBool(en_next[s]))
       IN /\ scc_done' = scc_done \cup {"main"}
          /\ scc_accept' = [scc_accept EXCEPT !["main"] = acc]
    /\ UNCHANGED <<phase, edges_done, ev_bits, ev_failed, ev_published, imp_memo, imp_checked,
                   en_next, en_fair, proj_cache, partial_fallback,
                   singleton_refined, live_verdict>>

\* src/liveness.zig:370-387, src/liveness_ufscc.zig:215, src/liveness_ufscc_accept.zig:54-137
\* Singleton {4} has real self-loop "act" (violating action Streett ea_a) PLUS borrowed CSR
\* virtual "stutter" (satisfying action Streett ea_a). Visitor.refine must NOT short-circuit
\* FALSE on viol_a /= {}; it refines to the surviving virtual stutter self-loop.
UfsccCheckSingleton ==
    /\ phase = "ufscc"
    /\ "single" \notin scc_done
    /\ LET stutter_survives == ~BugWrongSingletonWf
           wf_ok == ~SymToBool(en_next[4]) /\ ~SymToBool(en_fair[4])
           acc == wf_ok /\ stutter_survives
       IN /\ scc_done' = scc_done \cup {"single"}
          /\ scc_accept' = [scc_accept EXCEPT !["single"] = acc]
          /\ singleton_refined' = stutter_survives
    /\ UNCHANGED <<phase, edges_done, ev_bits, ev_failed, ev_published, imp_memo, imp_checked,
                   en_next, en_fair, proj_cache, partial_fallback, live_verdict>>

FinishUfsccPhase ==
    /\ phase = "ufscc"
    /\ scc_done = Sccs
    /\ phase' = "done"
    /\ live_verdict' = IF scc_accept["main"] \/ scc_accept["single"]
                       THEN "violated" ELSE "satisfied"
    /\ UNCHANGED <<edges_done, ev_bits, ev_failed, ev_published, imp_memo, imp_checked,
                   en_next, en_fair, proj_cache, partial_fallback, scc_done, scc_accept,
                   singleton_refined>>

\* Re-initializes all caches for a subsequent check epoch (models reset_scratch / fresh run,
\* preserving CHECK_DEADLOCK TRUE with zero stutter-only Next actions).
ResetForNextCheck ==
    /\ phase = "done"
    /\ phase' = "bfs"
    /\ edges_done' = {}
    /\ ev_bits' = [s \in States |-> FALSE]
    /\ ev_failed' = FALSE
    /\ ev_published' = FALSE
    /\ imp_memo' = [k \in ImpKeys |-> "none"]
    /\ imp_checked' = [e \in EdgeIds |-> "none"]
    /\ en_next' = [s \in States |-> "none"]
    /\ en_fair' = [s \in States |-> "none"]
    /\ proj_cache' = [k \in ProjKeys |-> "none"]
    /\ partial_fallback' = FALSE
    /\ scc_done' = {}
    /\ scc_accept' = [c \in Sccs |-> FALSE]
    /\ singleton_refined' = FALSE
    /\ live_verdict' = "none"

Next ==
    \/ \E e \in EdgeIds : BfsEmitRaw(e)
    \/ BfsEvidenceFail
    \/ BfsPublishAndAdvance
    \/ \E s \in States : ResolveEnabledNext(s)
    \/ \E s \in States : ResolveEnabledFair(s)
    \/ \E s \in States : ResolveEnabledFairFallback(s)
    \/ FinishEnabledPhase
    \/ UfsccCheckMain
    \/ UfsccCheckSingleton
    \/ FinishUfsccPhase
    \/ ResetForNextCheck

Spec == Init /\ [][Next]_vars

\* ---- Safety Invariants & Uncached Oracle Equivalence ----

TypeOK ==
    /\ phase \in {"bfs", "enabled", "ufscc", "done"}
    /\ edges_done \subseteq EdgeIds
    /\ ev_bits \in [States -> BOOLEAN]
    /\ ev_failed \in BOOLEAN
    /\ ev_published \in BOOLEAN
    /\ imp_memo \in [ImpKeys -> {"none", "ok_t", "ok_f", "err"}]
    /\ imp_checked \in [EdgeIds -> {"none", "ok_t", "ok_f", "err"}]
    /\ en_next \in [States -> {"none", "T", "F"}]
    /\ en_fair \in [States -> {"none", "T", "F"}]
    /\ proj_cache \in [ProjKeys -> {"none", "T", "F", "err"}]
    /\ partial_fallback \in BOOLEAN
    /\ scc_done \subseteq Sccs
    /\ scc_accept \in [Sccs -> BOOLEAN]
    /\ singleton_refined \in BOOLEAN
    /\ live_verdict \in {"none", "violated", "satisfied"}

PhaseAndCacheDiscipline ==
    /\ (phase = "bfs") =>
           /\ ~ev_published
           /\ ~partial_fallback
           /\ ~singleton_refined
           /\ scc_done = {}
           /\ live_verdict = "none"
           /\ \A s \in States : en_next[s] = "none" /\ en_fair[s] = "none"
           /\ \A s \in States : proj_cache[ProjKey(s)] = "none"
           /\ \A e \in EdgeIds : (e \in edges_done) <=> (imp_checked[e] /= "none")
           /\ (edges_done = {}) => (~ev_failed /\ (\A s \in States : ~ev_bits[s]) /\ (\A e \in EdgeIds : imp_memo[ImpKey(e)] = "none"))
    /\ (phase /= "bfs") => edges_done = EdgeIds
    /\ (phase = "enabled") => (scc_done = {} /\ live_verdict = "none" /\ ~singleton_refined)
    /\ (phase \in {"ufscc", "done"}) =>
           \A s \in States : en_next[s] /= "none" /\ en_fair[s] /= "none"
    /\ (phase = "done") => (scc_done = Sccs /\ live_verdict /= "none")
    /\ ("single" \in scc_done) => (singleton_refined = ~BugWrongSingletonWf)
    /\ (edges_done /= {}) =>
           \A s \in States :
               ev_bits[s] = (\E e \in edges_done : EdgeOf(e).src = s /\ EdgeChangesV(e))

EvidenceSoundness ==
    ev_published =>
        /\ ~ev_failed
        /\ edges_done = EdgeIds
        /\ \A s \in States : ev_bits[s] = ExactEnabledNext(s)

EnabledOracleAgreement ==
    /\ \A s \in States :
           en_next[s] /= "none" => SymToBool(en_next[s]) = ExactEnabledNext(s)
    /\ \A s \in States :
           en_fair[s] /= "none" => SymToBool(en_fair[s]) = ExactEnabledFair(s)
    /\ \A s \in States :
           proj_cache[ProjKey(s)] /= "none" =>
               SymToBool(proj_cache[ProjKey(s)]) = ExactEnabledFair(s)

ImpliedActionOracleAgreement ==
    /\ \A e \in EdgeIds :
           imp_checked[e] /= "none" => imp_checked[e] = ExactImpEval(e)
    /\ \A e \in EdgeIds :
           imp_memo[ImpKey(e)] /= "none" => imp_memo[ImpKey(e)] = ExactImpEval(e)

LivenessOracleAgreement ==
    /\ \A c \in Sccs :
           c \in scc_done => scc_accept[c] = ExactSccAccept(c)
    /\ phase = "done" =>
           (live_verdict = "violated") = ExactLiveOracle

NoErrorCached ==
    /\ \A e \in edges_done : imp_memo[ImpKey(e)] /= "err"
    /\ \A s \in States : en_fair[s] /= "none" => proj_cache[ProjKey(s)] /= "err"
    /\ ev_published => ~ev_failed
    /\ \A e \in edges_done :
           ExactImpEval(e) = "err" => imp_checked[e] = "err"

\* ---- Reachability Observations (for ttla quality anti-theater checks) ----

ObsEvidencePublished == ev_published /\ phase = "done"
ObsEvidenceFallback == ev_failed /\ ~ev_published /\ phase = "done"
ObsPartialFallback == partial_fallback /\ phase = "done"
ObsSingletonRefined == singleton_refined /\ "single" \in scc_done
ObsImpCacheHit == {1, 6} \subseteq edges_done /\ ImpKey(1) = ImpKey(6) /\ imp_memo[ImpKey(1)] = "ok_t"
ObsProjCacheHit == en_fair[1] /= "none" /\ en_fair[5] /= "none" /\ ProjKey(1) = ProjKey(5) /\ proj_cache[ProjKey(1)] = "F"
ObsPartialErrObserved == imp_checked[4] = "err" /\ phase = "done"

====
