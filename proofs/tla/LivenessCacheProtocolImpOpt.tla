---- MODULE LivenessCacheProtocolImpOpt ----
\* Formal soundness proof for Wave 2A Lane 1 implied-action optimizations:
\* - 1-bit unchanged(w) projection key for strictly stutter-only vars w \in v \ vars(A)
\*   while keeping full (s[y], t[y]) words for mixed vars y \in vars(A) \cap v
\*   (src/general_ir_packed_fold.zig, src/general_ir_vm_call.zig)
\* - Guarded/certified stutter-skip on pure-total [A]_v (with fallback on uncertified partial
\*   errors and strict exclusion of bare actions A) (src/general_ir_imp_opt.zig,
\*   src/general_bfs_imp_eval.zig)
\* - Per-parent exact raw (s, t) dedup and O(1) ordinal projection indexing
\*   (src/general_bfs_imp_eval.zig, src/general_ir_vm_call.zig)
EXTENDS Naturals, FiniteSets

CONSTANTS
    BugDropUnchBit,          \* NEGATIVE CONTROL: drop 1-bit unchanged(w) from [A]_v projection key
    BugCollapseMixed,        \* NEGATIVE CONTROL: collapse mixed var y (in both A and v) to 1 bit
    BugStutterSkipBare,      \* NEGATIVE CONTROL: stutter-skip bare action A (not [A]_v)
    BugStutterSkipPartialErr \* NEGATIVE CONTROL: stutter-skip [A]_v when A has uncertified error

\* ---- Concrete 8-state transition system over 4 variables (x, y, w, z) ----
\*   x: value-read in A_1 and A_2 (full-word key)
\*   y: MIXED var read by value in A_1 AND in _<<x, y, w>> (MUST stay full-word!)
\*   w: STUTTER-ONLY var appearing ONLY in _<<x, y, w>> (keyed as 1 bit: w' = w)
\*   z: UNREAD var dropped from projection key (yields genuine hits)
\*
\*   States:
\*     1: (x=0, y=0, w=0, z=0)
\*     2: (x=0, y=0, w=1, z=1)   \* w differs from s=1; self-loop 2->2 has w'=w=TRUE (1-bit hit!)
\*     3: (x=0, y=0, w=1, z=0)   \* transition 1->3 has same (x,y) as 1->1 but w'=0->1 (w'#w!)
\*     4: (x=1, y=0, w=0, z=0)   \* transition 1->4 has x:0->1, y:0->0 (A_1 holds)
\*     5: (x=0, y=1, w=0, z=0)   \* parent with y=1
\*     6: (x=1, y=1, w=0, z=0)   \* transition 5->6 has x:0->1, y:1->1 (y'=y TRUE, but A_1 fails!)
\*     7: (x=2, y=0, w=0, z=0)   \* partial-error state (x=2 triggers 1 \div (x - 2) in A_1!)
States == 1..7

XOf(s) == CASE s \in {1, 2, 3, 5} -> 0 [] s \in {4, 6} -> 1 [] OTHER -> 2
YOf(s) == IF s \in {5, 6} THEN 1 ELSE 0
WOf(s) == IF s \in {2, 3} THEN 1 ELSE 0
ZOf(s) == IF s = 2 THEN 1 ELSE 0

\* 7 concrete edges (including a duplicate raw (1->4) edge e=7 from parent 1 for raw dedup):
\*   e=1: 1 -> 1  (stutter, cert total, w:0->0 => BoxProp=ok_t, BareProp=ok_f)
\*   e=2: 2 -> 2  (stutter, cert total, w:1->1 => 1-bit key matches e=1! BoxProp=ok_t, BareProp=ok_f)
\*   e=3: 1 -> 3  (non-stutter on w: 0->1, same (x,y) as e=1 => BoxProp=ok_f!)
\*   e=4: 1 -> 4  (x:0->1, y:0->0, w:0->0 => BoxProp=ok_t, BareProp=ok_t)
\*   e=5: 5 -> 6  (x:0->1, y:1->1, w:0->0 => mixed y=1 makes A_1 FALSE => BoxProp=ok_f!)
\*   e=6: 7 -> 7  (stutter on x=2 => uncertified partial error in A_1 => BoxProp=err!)
\*   e=7: 1 -> 4  (duplicate raw successor of parent 1 identical to e=4 => raw dedup hit!)
EdgeIds == 1..7
EdgeOf(e) ==
    CASE e = 1 -> [src |-> 1, dst |-> 1]
      [] e = 2 -> [src |-> 2, dst |-> 2]
      [] e = 3 -> [src |-> 1, dst |-> 3]
      [] e = 4 -> [src |-> 1, dst |-> 4]
      [] e = 5 -> [src |-> 5, dst |-> 6]
      [] e = 6 -> [src |-> 7, dst |-> 7]
      [] OTHER -> [src |-> 1, dst |-> 4]

IsConcreteStutter(e) ==
    LET ed == EdgeOf(e)
        s == ed.src
        t == ed.dst
    IN XOf(s) = XOf(t) /\ YOf(s) = YOf(t) /\ WOf(s) = WOf(t) /\ ZOf(s) = ZOf(t)

\* Dynamic certification predicate for BoxProp: certified total iff x /= 2 (safe domain).
BoxCertified(e) == XOf(EdgeOf(e).src) /= 2 /\ XOf(EdgeOf(e).dst) /= 2

\* ---- Exact Uncached TLC Oracles for Both Ordinals (1 = BoxProp, 2 = BareProp) ----

\* Ordinal 1: BoxProp == [][A_1]_<<x, y, w>>
\* where A_1 == (x = 2 => ERR) /\ (x = 0 /\ x' = 1 /\ y = 0 /\ y' = 0)
\* Note: TLC evaluates A_1 before <<x', y', w'>> = <<x, y, w>>, so x=2 errors even on stutter!
ExactBoxEval(e) ==
    LET ed == EdgeOf(e)
        s == ed.src
        t == ed.dst
    IN IF XOf(s) = 2 THEN "err"
       ELSE IF XOf(s) = 0 /\ XOf(t) = 1 /\ YOf(s) = 0 /\ YOf(t) = 0 THEN "ok_t"
       ELSE IF XOf(s) = XOf(t) /\ YOf(s) = YOf(t) /\ WOf(s) = WOf(t) THEN "ok_t"
       ELSE "ok_f"

\* Ordinal 2: BareProp == [](x' /= x)  (bare action, NOT [A]_v!)
ExactBareEval(e) ==
    LET ed == EdgeOf(e)
    IN IF XOf(ed.src) /= XOf(ed.dst) THEN "ok_t" ELSE "ok_f"

ExactEval(ord, e) == IF ord = 1 THEN ExactBoxEval(e) ELSE ExactBareEval(e)

\* ---- Projection Key for Ordinal 1 (BoxProp) ----
\* Clean: full (x, x', y, y') + 1-bit unchanged(w); z dropped.
\* BugDropUnchBit: drops unchanged(w) bit (collides e=1 and e=3!).
\* BugCollapseMixed: collapses mixed y to 1-bit y'=y (collides e=4 and e=5!).
BoolBit(b) == IF b THEN 1 ELSE 0

BoxProjKey(e) ==
    LET ed == EdgeOf(e)
        s == ed.src
        t == ed.dst
        y_part == IF BugCollapseMixed
                  THEN <<BoolBit(YOf(s) = YOf(t)), 0>>
                  ELSE <<YOf(s), YOf(t)>>
        w_bit  == IF BugDropUnchBit THEN 0 ELSE BoolBit(WOf(s) = WOf(t))
    IN <<XOf(s), XOf(t), y_part[1], y_part[2], w_bit>>

BoxProjKeys == {BoxProjKey(e) : e \in EdgeIds}
RawPairs == {<<EdgeOf(e).src, EdgeOf(e).dst>> : e \in EdgeIds}
Ords == {1, 2}

\* ---- Protocol State ----

VARIABLES
    edges_done,      \* SUBSET EdgeIds checked so far
    parent_dedup,    \* SUBSET RawPairs already verified without failure
    box_memo,        \* [BoxProjKeys -> {"none", "ok_t", "ok_f", "err"}] (ordinal 1 memo)
    checked,         \* [Ords \X EdgeIds -> {"none", "ok_t", "ok_f", "err"}]
    saw_unch_hit,    \* BOOLEAN: observed genuine 1-bit unchanged(w) hit across distinct w values
    saw_stutter_skip,\* BOOLEAN: observed certified [A]_v stutter-skip
    saw_raw_dedup    \* BOOLEAN: observed per-parent raw (s, t) dedup hit

vars == <<edges_done, parent_dedup, box_memo, checked,
          saw_unch_hit, saw_stutter_skip, saw_raw_dedup>>

Init ==
    /\ edges_done = {}
    /\ parent_dedup = {}
    /\ box_memo = [k \in BoxProjKeys |-> "none"]
    /\ checked = [p \in Ords \X EdgeIds |-> "none"]
    /\ saw_unch_hit = FALSE
    /\ saw_stutter_skip = FALSE
    /\ saw_raw_dedup = FALSE

\* Evaluates ordinal 1 (BoxProp) with certified stutter-skip and 1-bit unchanged(w) memo.
EvalBoxOpt(e) ==
    LET k == BoxProjKey(e)
        can_skip == IsConcreteStutter(e) /\ (BoxCertified(e) \/ BugStutterSkipPartialErr)
        cached == box_memo[k]
    IN IF can_skip THEN [res |-> "ok_t", skipped |-> TRUE, hit |-> FALSE, store |-> FALSE]
       ELSE IF cached /= "none" THEN [res |-> cached, skipped |-> FALSE, hit |-> TRUE, store |-> FALSE]
       ELSE LET exact == ExactBoxEval(e)
            IN [res |-> exact, skipped |-> FALSE, hit |-> FALSE,
                store |-> (exact \in {"ok_t", "ok_f"})]

\* Evaluates ordinal 2 (BareProp): never stutter-skips unless BugStutterSkipBare is set.
EvalBareOpt(e) ==
    IF IsConcreteStutter(e) /\ BugStutterSkipBare THEN "ok_t" ELSE ExactBareEval(e)

CheckEdge(e) ==
    /\ e \notin edges_done
    /\ LET ed == EdgeOf(e)
           rp == <<ed.src, ed.dst>>
       IN \/ /\ rp \in parent_dedup
             \* Per-parent raw (s, t) dedup: only entered after an identical (s, t) passed!
             /\ edges_done' = edges_done \cup {e}
             /\ checked' = [checked EXCEPT ![<<1, e>>] = "ok_t", ![<<2, e>>] = "ok_t"]
             /\ saw_raw_dedup' = TRUE
             /\ UNCHANGED <<parent_dedup, box_memo, saw_unch_hit, saw_stutter_skip>>
          \/ /\ rp \notin parent_dedup
             /\ LET b == EvalBoxOpt(e)
                    r2 == EvalBareOpt(e)
                    k == BoxProjKey(e)
                    both_pass == (b.res = "ok_t") /\ (r2 = "ok_t")
                IN /\ edges_done' = edges_done \cup {e}
                   /\ checked' = [checked EXCEPT ![<<1, e>>] = b.res, ![<<2, e>>] = r2]
                   /\ box_memo' = IF b.store THEN [box_memo EXCEPT ![k] = b.res] ELSE box_memo
                   /\ parent_dedup' = IF both_pass THEN parent_dedup \cup {rp} ELSE parent_dedup
                   /\ saw_stutter_skip' = (saw_stutter_skip \/ b.skipped)
                   /\ saw_unch_hit' = (saw_unch_hit \/ (b.hit /\ e = 2))
                   /\ UNCHANGED saw_raw_dedup

\* Also allow testing BoxProp via projection memo on stutter edges without stutter-skip
\* (models workers/paths where stutter-skip isn't taken so 1-bit unchanged(w) hit is exercised!).
CheckEdgeViaMemoOnly(e) ==
    /\ e \in {1, 2}
    /\ e \notin edges_done
    /\ LET k == BoxProjKey(e)
           cached == box_memo[k]
           res1 == IF cached /= "none" THEN cached ELSE ExactBoxEval(e)
           r2 == EvalBareOpt(e)
       IN /\ edges_done' = edges_done \cup {e}
          /\ checked' = [checked EXCEPT ![<<1, e>>] = res1, ![<<2, e>>] = r2]
          /\ box_memo' = IF cached = "none" /\ res1 \in {"ok_t", "ok_f"}
                         THEN [box_memo EXCEPT ![k] = res1] ELSE box_memo
          /\ saw_unch_hit' = (saw_unch_hit \/ (cached /= "none" /\ e \in {1, 2}))
          /\ UNCHANGED <<parent_dedup, saw_stutter_skip, saw_raw_dedup>>

ResetEpoch ==
    /\ edges_done = EdgeIds
    /\ edges_done' = {}
    /\ parent_dedup' = {}
    /\ box_memo' = [k \in BoxProjKeys |-> "none"]
    /\ checked' = [p \in Ords \X EdgeIds |-> "none"]
    /\ UNCHANGED <<saw_unch_hit, saw_stutter_skip, saw_raw_dedup>>

Next ==
    \/ \E e \in EdgeIds : CheckEdge(e)
    \/ \E e \in {1, 2} : CheckEdgeViaMemoOnly(e)
    \/ ResetEpoch

Spec == Init /\ [][Next]_vars

\* ---- Safety Invariants ----

TypeOK ==
    /\ edges_done \subseteq EdgeIds
    /\ parent_dedup \subseteq RawPairs
    /\ box_memo \in [BoxProjKeys -> {"none", "ok_t", "ok_f", "err"}]
    /\ checked \in [Ords \X EdgeIds -> {"none", "ok_t", "ok_f", "err"}]
    /\ saw_unch_hit \in BOOLEAN
    /\ saw_stutter_skip \in BOOLEAN
    /\ saw_raw_dedup \in BOOLEAN
StateDiscipline ==
    /\ TypeOK
    /\ \A e \in EdgeIds : (e \in edges_done) => (checked[<<1, e>>] /= "none" /\ checked[<<2, e>>] /= "none")

ImpliedActionOracleAgreement ==
    /\ \A e \in EdgeIds :
           \A ord \in Ords :
               checked[<<ord, e>>] /= "none" => checked[<<ord, e>>] = ExactEval(ord, e)
    /\ \A e \in EdgeIds :
           box_memo[BoxProjKey(e)] /= "none" => box_memo[BoxProjKey(e)] = ExactBoxEval(e)

NoErrorCachedOrMasked ==
    /\ \A e \in edges_done : box_memo[BoxProjKey(e)] /= "err"
    /\ \A e \in edges_done : ExactBoxEval(e) = "err" => checked[<<1, e>>] = "err"

RawDedupSound ==
    \A rp \in parent_dedup :
        \A e \in EdgeIds :
            (EdgeOf(e).src = rp[1] /\ EdgeOf(e).dst = rp[2]) =>
                (ExactBoxEval(e) = "ok_t" /\ ExactBareEval(e) = "ok_t")

\* ---- Anti-Theater Reachability Observations ----

ObsUnchBitCacheHit == saw_unch_hit /\ edges_done = EdgeIds
ObsStutterSkipped == saw_stutter_skip /\ edges_done = EdgeIds
ObsPartialErrPreserved == 6 \in edges_done /\ checked[<<1, 6>>] = "err" /\ edges_done = EdgeIds
ObsRawDedupHit == saw_raw_dedup /\ edges_done = EdgeIds
ObsBareStutterRejected == 1 \in edges_done /\ checked[<<2, 1>>] = "ok_f" /\ edges_done = EdgeIds

====
