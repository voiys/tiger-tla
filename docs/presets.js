window.TIGER_TLA_PRESETS = [
  {
    id: "diehard",
    name: "Die Hard (Water Jugs) — Counterexample",
    note: "Finds the shortest 6-step path to 4 gallons in ~1 ms",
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
    name: "Lost Update Race Condition — Bug Catcher",
    note: "Two workers increment a shared counter without a lock",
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
    id: "pluscal-peterson",
    name: "Peterson's Mutex (PlusCal) — Verified Safe",
    note: "Auto-translates PlusCal in WASM and proves mutual exclusion",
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
    name: "Unbounded Bank (1..10^9) — Symbolic Proof",
    note: "Proves invariant over 1 billion states in milliseconds via --symbolic",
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
    name: "Symmetric Quorum Votes — Auto-Symmetry",
    note: "Toggle Auto-Sym to watch 6,561 states collapse to 45!",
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
