window.TIGER_TLA_PRESETS = [
  {
    id: "diehard",
    name: "Die Hard water jugs",
    note: "The invariant fails: the trace is the shortest way to measure 4 gallons.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE DieHard ----
EXTENDS Naturals
VARIABLES small, big

Init == small = 0 /\\ big = 0

FillSmall == small' = 3 /\\ big' = big
FillBig   == big' = 5 /\\ small' = small
EmptySmall == small' = 0 /\\ big' = big
EmptyBig   == big' = 0 /\\ small' = small

SmallToBig ==
  IF small + big <= 5
  THEN big' = small + big /\\ small' = 0
  ELSE big' = 5 /\\ small' = small - (5 - big)

BigToSmall ==
  IF small + big <= 3
  THEN small' = small + big /\\ big' = 0
  ELSE small' = 3 /\\ big' = big - (3 - small)

Next ==
  \\/ FillSmall \\/ FillBig \\/ EmptySmall \\/ EmptyBig
  \\/ SmallToBig \\/ BigToSmall

NotSolved == big # 4
====`,
    cfg: `INIT Init
NEXT Next
INVARIANT NotSolved`
  },
  {
    id: "race",
    name: "Lost update",
    note: "Two workers increment a shared counter without a lock.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE LostUpdate ----
EXTENDS Naturals
CONSTANT Procs
VARIABLES counter, pc, local

Init ==
  /\\ counter = 0
  /\\ pc = [p \\in Procs |-> "read"]
  /\\ local = [p \\in Procs |-> 0]

Read(p) ==
  /\\ pc[p] = "read"
  /\\ local' = [local EXCEPT ![p] = counter]
  /\\ pc' = [pc EXCEPT ![p] = "write"]
  /\\ UNCHANGED counter

Write(p) ==
  /\\ pc[p] = "write"
  /\\ counter' = local[p] + 1
  /\\ pc' = [pc EXCEPT ![p] = "done"]
  /\\ UNCHANGED local

Done ==
  /\\ \\A p \\in Procs : pc[p] = "done"
  /\\ UNCHANGED <<counter, pc, local>>

Next ==
  \\/ (\\E p \\in Procs : Read(p) \\/ Write(p))
  \\/ Done

NoLostUpdate ==
  (\\A p \\in Procs : pc[p] = "done") => counter = 2
====`,
    cfg: `CONSTANT Procs = {"w1", "w2"}
INIT Init
NEXT Next
INVARIANT NoLostUpdate`
  },
  {
    id: "philosophers",
    name: "Dining philosophers",
    note: "Everyone takes the left fork first, so all three can end up holding one fork each.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE DiningPhilosophers ----
EXTENDS Naturals

N == 3
Seats == 0..(N - 1)
Left(s) == s
Right(s) == (s + 1) % N
Free == N

VARIABLES state, fork

Init ==
  /\\ state = [s \\in Seats |-> "thinking"]
  /\\ fork = [f \\in Seats |-> Free]

\\* Everyone reaches for the left fork first, then the right one.
TakeLeft(s) ==
  /\\ state[s] = "thinking"
  /\\ fork[Left(s)] = Free
  /\\ fork' = [fork EXCEPT ![Left(s)] = s]
  /\\ state' = [state EXCEPT ![s] = "has_left"]

TakeRight(s) ==
  /\\ state[s] = "has_left"
  /\\ fork[Right(s)] = Free
  /\\ fork' = [fork EXCEPT ![Right(s)] = s]
  /\\ state' = [state EXCEPT ![s] = "eating"]

PutDown(s) ==
  /\\ state[s] = "eating"
  /\\ fork' = [fork EXCEPT ![Left(s)] = Free, ![Right(s)] = Free]
  /\\ state' = [state EXCEPT ![s] = "thinking"]

Next == \\E s \\in Seats : TakeLeft(s) \\/ TakeRight(s) \\/ PutDown(s)
====`,
    cfg: `INIT Init
NEXT Next`
  },
  {
    id: "two-phase-commit",
    name: "Two-phase commit",
    note: "Three participants. No one commits while another aborts.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE TwoPhaseCommit ----
CONSTANT Participants

VARIABLES pState, cState, prepared, msgs

vars == <<pState, cState, prepared, msgs>>

Init ==
  /\\ pState = [p \\in Participants |-> "working"]
  /\\ cState = "init"
  /\\ prepared = {}
  /\\ msgs = {}

Prepare(p) ==
  /\\ pState[p] = "working"
  /\\ pState' = [pState EXCEPT ![p] = "prepared"]
  /\\ msgs' = msgs \\cup {[type |-> "prepared", from |-> p]}
  /\\ UNCHANGED <<cState, prepared>>

\\* A participant may also give up before preparing.
Refuse(p) ==
  /\\ pState[p] = "working"
  /\\ pState' = [pState EXCEPT ![p] = "aborted"]
  /\\ UNCHANGED <<cState, prepared, msgs>>

RecvPrepared(p) ==
  /\\ cState = "init"
  /\\ [type |-> "prepared", from |-> p] \\in msgs
  /\\ prepared' = prepared \\cup {p}
  /\\ UNCHANGED <<pState, cState, msgs>>

Commit ==
  /\\ cState = "init"
  /\\ prepared = Participants
  /\\ cState' = "committed"
  /\\ msgs' = msgs \\cup {[type |-> "commit"]}
  /\\ UNCHANGED <<pState, prepared>>

Abort ==
  /\\ cState = "init"
  /\\ cState' = "aborted"
  /\\ msgs' = msgs \\cup {[type |-> "abort"]}
  /\\ UNCHANGED <<pState, prepared>>

RecvDecision(p) ==
  \\/ /\\ [type |-> "commit"] \\in msgs
     /\\ pState' = [pState EXCEPT ![p] = "committed"]
     /\\ UNCHANGED <<cState, prepared, msgs>>
  \\/ /\\ [type |-> "abort"] \\in msgs
     /\\ pState[p] # "committed"
     /\\ pState' = [pState EXCEPT ![p] = "aborted"]
     /\\ UNCHANGED <<cState, prepared, msgs>>

Next ==
  \\/ Commit \\/ Abort
  \\/ \\E p \\in Participants : Prepare(p) \\/ Refuse(p) \\/ RecvPrepared(p) \\/ RecvDecision(p)

\\* No participant commits while another aborts.
Consistent ==
  \\A p, q \\in Participants : ~(pState[p] = "committed" /\\ pState[q] = "aborted")
====`,
    cfg: `CONSTANT Participants = {p1, p2, p3}
INIT Init
NEXT Next
INVARIANT Consistent
CHECK_DEADLOCK FALSE`
  },
  {
    id: "starvation",
    name: "Starvation",
    note: "Weak fairness isn't enough here: one process can wait forever while the other keeps taking the lock.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE Starvation ----
\\* Two processes share a lock. Whoever is waiting when it frees up may grab it,
\\* so a fast process can keep winning while the other waits forever.
Procs == {"a", "b"}

VARIABLES pc, lock

vars == <<pc, lock>>

Init == pc = [p \\in Procs |-> "idle"] /\\ lock = "free"

Want(p) == pc[p] = "idle" /\\ pc' = [pc EXCEPT ![p] = "waiting"] /\\ UNCHANGED lock

Enter(p) ==
  /\\ pc[p] = "waiting" /\\ lock = "free"
  /\\ lock' = p /\\ pc' = [pc EXCEPT ![p] = "critical"]

Leave(p) == pc[p] = "critical" /\\ lock' = "free" /\\ pc' = [pc EXCEPT ![p] = "idle"]

Next == \\E p \\in Procs : Want(p) \\/ Enter(p) \\/ Leave(p)

Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)

NoStarvation == \\A p \\in Procs : pc[p] = "waiting" ~> pc[p] = "critical"
====`,
    cfg: `SPECIFICATION Spec
PROPERTY NoStarvation`
  },
  {
    id: "pluscal-peterson",
    name: "Peterson's mutex (PlusCal)",
    note: "Mutual exclusion holds.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE Peterson ----
EXTENDS Naturals

(* --algorithm Peterson {
  variables flag = [i \\in {0, 1} |-> FALSE], turn = 0;
  process (P \\in {0, 1})
  {
    a1: while (TRUE) {
      a2: flag[self] := TRUE;
      a3: turn := 1 - self;
      a4: await (flag[1 - self] = FALSE) \\/ (turn = self);
      cs: skip;
      a5: flag[self] := FALSE;
    }
  }
} *)

MutualExclusion == ~(pc[0] = "cs" /\\ pc[1] = "cs")
====`,
    cfg: `SPECIFICATION Spec
INVARIANT MutualExclusion`
  },
  {
    id: "symbolic-bank",
    name: "Bank transfers",
    note: "Too many states to enumerate. Symbolic checking proves the invariant instead.",
    deadlock: false,
    symbolic: true,
    symmetry: false,
    tla: `---- MODULE SymbolicBank ----
EXTENDS Integers
VARIABLES alice, bob

Init ==
  /\\ alice \\in 1..1000000000
  /\\ bob = 1000000000 - alice

Transfer(amt) ==
  /\\ amt <= alice
  /\\ alice' = alice - amt
  /\\ bob' = bob + amt

Next ==
  \\/ (\\E amt \\in 1..1000000000 : Transfer(amt))
  \\/ UNCHANGED <<alice, bob>>

TotalConserved ==
  alice >= 0 /\\ bob >= 0 /\\ alice + bob = 1000000000
====`,
    cfg: `INIT Init
NEXT Next
INVARIANT TotalConserved`
  },
  {
    id: "auto-symmetry",
    name: "Quorum votes",
    note: "With Symmetry on, 6,561 states reduce to 45.",
    deadlock: false,
    symbolic: false,
    symmetry: true,
    tla: `---- MODULE SymVotes ----
CONSTANT Nodes
VARIABLE state

Init == state = [n \\in Nodes |-> "idle"]

Vote(n, v) ==
  /\\ state[n] = "idle"
  /\\ state' = [state EXCEPT ![n] = v]

Next ==
  \\/ (\\E n \\in Nodes : Vote(n, "yes") \\/ Vote(n, "no"))
  \\/ UNCHANGED state

TypeOK == \\A n \\in Nodes : state[n] \\in {"idle", "yes", "no"}
====`,
    cfg: `CONSTANT Nodes = {n1, n2, n3, n4, n5, n6, n7, n8}
INIT Init
NEXT Next
INVARIANT TypeOK`
  }
];
