-------------------------- MODULE MetalTraceRerun --------------------------
EXTENDS Integers, FiniteSets, Sequences

(*
  Design proof for 0%-overhead rerun-on-failure GPU trace reconstruction
  (`#26` Section 2 / `src/gpu_metal_trace.zig`).

  Exhaustively verifies all four regimes (`clean`, `init_viol`, `inv`,
  `deadlock`) over a diamond graph where Pass 1 and Pass 2 independently
  pick nondeterministic parallel winning parents:
    - ZeroOverheadOnPass: passing runs NEVER allocate parent buffers or
      launch a rerun (`~parentAlloc /\ phase /= "rerun"`).
    - TargetAlwaysFound: despite independent thread-scheduling / parent-winner
      nondeterminism between Pass 1 and Pass 2, the violation target
      (`violParent` for invariant/implied-action, `violState` for deadlock)
      is ALWAYS present in `rerunFront[TargetWave + 1]`.
    - WitnessValid: the reconstructed witness starts in `InitStates`, follows
      legal `Edges` at every step, has exact shortest length, and ends at a
      state that actually exhibits the reported violation.
*)

CONSTANTS
    BugAllocParentOnPass,
    BugOffByOneDepth,
    BugWrongTargetForInv,
    BugCorruptParentCompact

VARIABLES
    mode,          \* "clean" | "init_viol" | "inv" | "deadlock"
    phase,         \* "fast" | "rerun" | "done"
    parentAlloc,   \* TRUE iff parent-tracking buffers were allocated
    wave,          \* Current BFS wave index (0..4)
    visited,       \* Visited set of current pass
    frontier,      \* Current frontier set (Pass 1)
    violKind,      \* "none" | "inv" | "deadlock"
    violDepth,     \* Depth at which violation was found (0 = Init, d >= 1 = wave d)
    violState,     \* Violating state word (or -1)
    violParent,    \* Parent of violating state for inv (or -1 for init/deadlock)
    rerunFront,    \* Seq of sets: rerunFront[w+1] = states in frontier at depth w
    rerunParent,   \* [depth -> [state -> parent_state]] chosen nondeterministically
    targetFound,   \* TRUE if target state found in rerunFront[TargetWave + 1]
    witness        \* Reconstructed sequence of states <<s_0, ..., s_k>>

vars == <<mode, phase, parentAlloc, wave, visited, frontier,
          violKind, violDepth, violState, violParent,
          rerunFront, rerunParent, targetFound, witness>>

States == 0..5
InitStates == {0}
EmptyParentMap == [d \in 0..3 |-> [s \in States |-> -1]]

\* Diamond graph: 0 -> {1, 2} -> 3 -> {4 (inv) | {} (deadlock) | 5 (clean)}
Succs(m, s) ==
    CASE s = 0 -> {1, 2}
      [] s = 1 -> {3}
      [] s = 2 -> {3}
      [] s = 3 -> IF m = "inv" THEN {4}
                  ELSE IF m = "deadlock" THEN {}
                  ELSE {5}
      [] s = 4 -> {4}
      [] s = 5 -> {5}
      [] OTHER -> {}

ViolatesInv(m, s) ==
    (m = "init_viol" /\ s = 0) \/ (m = "inv" /\ s = 4)

IsDeadlock(m, s) ==
    Succs(m, s) = {}

AllSuccsOf(m, S) ==
    UNION { Succs(m, s) : s \in S }

Init ==
    /\ mode \in {"clean", "init_viol", "inv", "deadlock"}
    /\ phase = "fast"
    /\ parentAlloc = BugAllocParentOnPass
    /\ wave = 0
    /\ visited = InitStates
    /\ frontier = InitStates
    /\ violKind = "none"
    /\ violDepth = 0
    /\ violState = -1
    /\ violParent = -1
    /\ rerunFront = <<>>
    /\ rerunParent = EmptyParentMap
    /\ targetFound = FALSE
    /\ witness = <<>>

\* Fast Pass wave 0: check initial states for invariant violation.
FastCheckInit ==
    /\ phase = "fast"
    /\ wave = 0
    /\ IF \E s \in InitStates : ViolatesInv(mode, s) THEN
          LET bad == CHOOSE s \in InitStates : ViolatesInv(mode, s)
          IN /\ violKind' = "inv"
             /\ violDepth' = 0
             /\ violState' = bad
             /\ violParent' = -1
             /\ witness' = Append(<<>>, bad)
             /\ targetFound' = TRUE
             /\ phase' = "done"
             /\ UNCHANGED <<mode, wave, visited, frontier, parentAlloc,
                            rerunFront, rerunParent>>
       ELSE
          /\ wave' = 1
          /\ UNCHANGED <<mode, phase, parentAlloc, visited, frontier,
                         violKind, violDepth, violState, violParent,
                         rerunFront, rerunParent, targetFound, witness>>

\* Fast Pass wave w >= 1: expand frontier without parent tracking.
FastExpandWave ==
    /\ phase = "fast"
    /\ wave >= 1
    /\ IF frontier = {} THEN
          /\ phase' = "done"
          /\ UNCHANGED <<mode, parentAlloc, wave, visited, frontier,
                         violKind, violDepth, violState, violParent,
                         rerunFront, rerunParent, targetFound, witness>>
       ELSE IF \E p \in frontier : IsDeadlock(mode, p) THEN
          \E p \in frontier :
            /\ IsDeadlock(mode, p)
            /\ violKind' = "deadlock"
            /\ violDepth' = wave - 1
            /\ violState' = p
            /\ violParent' = -1
            /\ phase' = "rerun"
            /\ parentAlloc' = TRUE
            /\ wave' = 0
            /\ visited' = InitStates
            /\ frontier' = InitStates
            /\ rerunFront' = Append(<<>>, InitStates)
            /\ UNCHANGED <<mode, rerunParent, targetFound, witness>>
       ELSE
          LET nextAll == AllSuccsOf(mode, frontier) \ visited
          IN IF \E s \in nextAll : ViolatesInv(mode, s) THEN
                \E p \in frontier, s \in nextAll :
                  /\ s \in Succs(mode, p)
                  /\ ViolatesInv(mode, s)
                  /\ violKind' = "inv"
                  /\ violDepth' = wave
                  /\ violState' = s
                  /\ violParent' = p
                  /\ phase' = "rerun"
                  /\ parentAlloc' = TRUE
                  /\ wave' = 0
                  /\ visited' = InitStates
                  /\ frontier' = InitStates
                  /\ rerunFront' = Append(<<>>, InitStates)
                  /\ UNCHANGED <<mode, rerunParent, targetFound, witness>>
             ELSE
                /\ visited' = visited \cup nextAll
                /\ frontier' = nextAll
                /\ wave' = wave + 1
                /\ UNCHANGED <<mode, phase, parentAlloc,
                               violKind, violDepth, violState, violParent,
                               rerunFront, rerunParent, targetFound, witness>>

TargetWave ==
    LET raw == IF violKind = "inv" THEN violDepth - 1 ELSE violDepth
    IN IF BugOffByOneDepth /\ raw > 0 THEN raw - 1 ELSE raw

TargetState ==
    IF violKind = "inv" /\ ~BugWrongTargetForInv THEN violParent ELSE violState

\* Rerun Pass: expand wave -> wave + 1 with nondeterministic parent winner on the diamond.
RerunStep ==
    /\ phase = "rerun"
    /\ wave < TargetWave
    /\ LET curF == rerunFront[wave + 1]
           nextF == AllSuccsOf(mode, curF) \ visited
       IN \E altP \in {1, 2} :
            LET pm == [s \in States |->
                        IF s \notin nextF THEN -1
                        ELSE IF BugCorruptParentCompact THEN 0
                        ELSE IF s = 3 /\ altP \in curF THEN altP
                        ELSE CHOOSE p \in curF : s \in Succs(mode, p)]
            IN /\ visited' = visited \cup nextF
               /\ rerunFront' = Append(rerunFront, nextF)
               /\ rerunParent' = [rerunParent EXCEPT ![wave + 1] = pm]
               /\ wave' = wave + 1
               /\ UNCHANGED <<mode, phase, parentAlloc, frontier,
                              violKind, violDepth, violState, violParent,
                              targetFound, witness>>

\* Rerun reached TargetWave: locate TargetState and walk backward to wave 0.
WalkWitness ==
    /\ phase = "rerun"
    /\ wave = TargetWave
    /\ LET lastSet == rerunFront[wave + 1]
           found == TargetState \in lastSet
       IN IF ~found THEN
             /\ targetFound' = FALSE
             /\ witness' = <<>>
             /\ phase' = "done"
             /\ UNCHANGED <<mode, parentAlloc, wave, visited, frontier,
                            violKind, violDepth, violState, violParent,
                            rerunFront, rerunParent>>
          ELSE
             LET p2 == IF wave >= 2 THEN rerunParent[2][TargetState] ELSE -1
                 p1 == IF wave >= 2 THEN rerunParent[1][p2]
                       ELSE IF wave = 1 THEN rerunParent[1][TargetState]
                       ELSE -1
                 s0 == Append(<<>>, TargetState)
                 s1 == Append(Append(<<>>, p1), TargetState)
                 s2 == Append(Append(Append(<<>>, p1), p2), TargetState)
                 prefix ==
                     IF wave = 0 THEN s0
                     ELSE IF wave = 1 THEN s1
                     ELSE s2
                 full ==
                     IF violKind = "inv" THEN Append(prefix, violState)
                     ELSE prefix
             IN /\ targetFound' = TRUE
                /\ witness' = full
                /\ phase' = "done"
                /\ UNCHANGED <<mode, parentAlloc, wave, visited, frontier,
                               violKind, violDepth, violState, violParent,
                               rerunFront, rerunParent>>

Restart ==
    /\ phase = "done"
    /\ phase' = "fast"
    /\ parentAlloc' = BugAllocParentOnPass
    /\ wave' = 0
    /\ visited' = InitStates
    /\ frontier' = InitStates
    /\ violKind' = "none"
    /\ violDepth' = 0
    /\ violState' = -1
    /\ violParent' = -1
    /\ rerunFront' = <<>>
    /\ rerunParent' = EmptyParentMap
    /\ targetFound' = FALSE
    /\ witness' = <<>>
    /\ UNCHANGED mode

Next ==
    \/ FastCheckInit
    \/ FastExpandWave
    \/ RerunStep
    \/ WalkWitness
    \/ Restart

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Safety Invariants
\* ---------------------------------------------------------------------------

TypeOK ==
    /\ mode \in {"clean", "init_viol", "inv", "deadlock"}
    /\ phase \in {"fast", "rerun", "done"}
    /\ parentAlloc \in BOOLEAN
    /\ wave \in 0..5
    /\ visited \subseteq States
    /\ frontier \subseteq States
    /\ violKind \in {"none", "inv", "deadlock"}
    /\ violDepth \in 0..4
    /\ violState \in States \cup {-1}
    /\ violParent \in States \cup {-1}
    /\ targetFound \in BOOLEAN
    /\ Len(rerunFront) \in 0..4
    /\ Len(witness) \in 0..4
    /\ targetFound => phase = "done"

PhaseConsistency ==
    /\ (phase = "fast" =>
          violKind = "none" /\ violDepth = 0 /\ violState = -1 /\
          violParent = -1 /\ rerunFront = <<>> /\ ~targetFound /\ witness = <<>>)
    /\ (phase = "rerun" =>
          parentAlloc /\ violKind /= "none" /\ Len(rerunFront) = wave + 1 /\
          wave <= TargetWave /\ ~targetFound /\ witness = <<>>)
    /\ (phase = "done" =>
          /\ (mode = "clean" => violKind = "none" /\ ~parentAlloc /\ witness = <<>>)
          /\ (mode = "init_viol" => violKind = "inv" /\ violDepth = 0 /\ ~parentAlloc)
          /\ (mode = "inv" => violKind = "inv" /\ violDepth = 3 /\ parentAlloc)
          /\ (mode = "deadlock" => violKind = "deadlock" /\ violDepth = 2 /\ parentAlloc))

ZeroOverheadOnPass ==
    (mode = "clean" \/ (phase = "fast" /\ violKind = "none")) =>
        ~parentAlloc /\ phase /= "rerun"

TargetAlwaysFound ==
    (phase = "done" /\ violKind /= "none") => targetFound

WitnessValid ==
    (phase = "done" /\ violKind /= "none") =>
        /\ Len(witness) = violDepth + 1
        /\ witness[1] \in InitStates
        /\ \A i \in 1..(Len(witness) - 1) :
              witness[i + 1] \in Succs(mode, witness[i])
        /\ IF violKind = "inv" THEN
              ViolatesInv(mode, witness[Len(witness)])
           ELSE
              IsDeadlock(mode, witness[Len(witness)])

ProtocolSound ==
    /\ PhaseConsistency
    /\ ZeroOverheadOnPass
    /\ TargetAlwaysFound
    /\ WitnessValid

\* Pure state-predicate reachability observations (for ttla suite)
ObsCleanDone == phase = "done" /\ mode = "clean"
ObsInitViolDone == phase = "done" /\ mode = "init_viol"
ObsInvDone == phase = "done" /\ mode = "inv" /\ witness[2] = 1
ObsInvAltDiamond == phase = "done" /\ mode = "inv" /\ witness[2] = 2
ObsDeadlockDone == phase = "done" /\ mode = "deadlock"
=============================================================================
