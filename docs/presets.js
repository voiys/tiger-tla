window.TIGER_TLA_PRESETS = [
  // ---- First 60 Seconds ----
  {
    id: "diehard",
    category: "First 60 Seconds",
    name: "Die Hard water jugs",
    note: "The invariant fails: the trace is the shortest way to measure 4 gallons.",
    hint: "Replace INVARIANT NotSolved with a valid invariant like big <= 5 to see a passing check.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE DieHard ----
EXTENDS Naturals
VARIABLES small, big

Init == small = 0 /\\ big = 0

FillSmall  == small' = 3 /\\ big' = big
FillBig    == big' = 5 /\\ small' = small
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
    id: "traffic-light",
    category: "First 60 Seconds",
    name: "Traffic light intersection",
    note: "Two perpendicular lights alternate safely so both directions are never green at once.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE TrafficLight ----
VARIABLES ns, ew

Colors == {"red", "yellow", "green"}

Init == ns = "green" /\\ ew = "red"

NSYellow == ns = "green"  /\\ ns' = "yellow" /\\ UNCHANGED ew
NSRed    == ns = "yellow" /\\ ns' = "red"    /\\ ew' = "green"
EWYellow == ew = "green"  /\\ ew' = "yellow" /\\ UNCHANGED ns
EWRed    == ew = "yellow" /\\ ew' = "red"    /\\ ns' = "green"

Next == NSYellow \\/ NSRed \\/ EWYellow \\/ EWRed

TypeOK == ns \\in Colors /\\ ew \\in Colors
NeverBothGreen == ~(ns = "green" /\\ ew = "green")
====`,
    cfg: `INIT Init
NEXT Next
INVARIANT TypeOK
INVARIANT NeverBothGreen`
  },
  {
    id: "bounded-counter",
    category: "First 60 Seconds",
    name: "Bounded counter (off-by-one)",
    note: "An off-by-one guard lets the counter exceed Max by 1.",
    hint: "Change count <= Max in Inc to count < Max so the counter stays within bounds.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE BoundedCounter ----
EXTENDS Naturals
CONSTANT Max
VARIABLE count

Init == count = 0

Inc ==
  /\\ count <= Max
  /\\ count' = count + 1

Dec ==
  /\\ count > 0
  /\\ count' = count - 1

Next == Inc \\/ Dec

InBounds == count <= Max
====`,
    cfg: `CONSTANT Max = 3
INIT Init
NEXT Next
INVARIANT InBounds`
  },
  {
    id: "hanoi",
    category: "First 60 Seconds",
    name: "Tower of Hanoi",
    note: "Negating the goal lets the checker find the shortest 7-move solution for 3 disks.",
    hint: "Change INVARIANT NotSolved to INVARIANT LegalPegs in Config to verify the rules hold.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE Hanoi ----
EXTENDS Naturals, Sequences
CONSTANT N
VARIABLE peg

Pegs == {1, 2, 3}
Disks == 1..N

Init == peg = [p \\in Pegs |-> IF p = 1 THEN [i \\in 1..N |-> i] ELSE <<>>]

CanMove(from, to) ==
  /\\ from # to
  /\\ peg[from] # <<>>
  /\\ IF peg[to] = <<>> THEN TRUE ELSE Head(peg[from]) < Head(peg[to])

Move(from, to) ==
  /\\ CanMove(from, to)
  /\\ peg' = [peg EXCEPT ![from] = Tail(@), ![to] = <<Head(peg[from])>> \\o @]

Next == \\E a, b \\in Pegs : Move(a, b)

LegalPegs ==
  \\A p \\in Pegs : \\A i \\in 1..Len(peg[p]) :
    \\A j \\in (i + 1)..Len(peg[p]) : peg[p][i] < peg[p][j]

NotSolved == Len(peg[3]) # N
====`,
    cfg: `CONSTANT N = 3
INIT Init
NEXT Next
INVARIANT LegalPegs
INVARIANT NotSolved`
  },

  // ---- Concurrency & Locks ----
  {
    id: "race",
    category: "Concurrency & Locks",
    name: "Lost update",
    note: "Two workers increment a shared counter without a lock.",
    hint: "Add a lock variable held from Read to Write, or combine the read and write into one step.",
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
    category: "Concurrency & Locks",
    name: "Dining philosophers",
    note: "Everyone takes the left fork first, so all three can end up holding one fork each.",
    hint: "Have philosopher 2 take Right(2) before Left(2) to break the circular wait.",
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
    id: "ticket-lock",
    category: "Concurrency & Locks",
    name: "FIFO ticket lock",
    note: "Three threads draw monotonically increasing tickets; mutual exclusion holds.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE TicketLock ----
EXTENDS Naturals
CONSTANTS Threads, MaxTicket
VARIABLES nextTicket, serving, myTicket, pc

Init ==
  /\\ nextTicket = 0
  /\\ serving = 0
  /\\ myTicket = [t \\in Threads |-> 0]
  /\\ pc = [t \\in Threads |-> "idle"]

TakeTicket(t) ==
  /\\ pc[t] = "idle"
  /\\ nextTicket < MaxTicket
  /\\ myTicket' = [myTicket EXCEPT ![t] = nextTicket]
  /\\ nextTicket' = nextTicket + 1
  /\\ pc' = [pc EXCEPT ![t] = "waiting"]
  /\\ UNCHANGED serving

EnterCS(t) ==
  /\\ pc[t] = "waiting"
  /\\ myTicket[t] = serving
  /\\ pc' = [pc EXCEPT ![t] = "cs"]
  /\\ UNCHANGED <<nextTicket, serving, myTicket>>

LeaveCS(t) ==
  /\\ pc[t] = "cs"
  /\\ serving' = serving + 1
  /\\ pc' = [pc EXCEPT ![t] = "idle"]
  /\\ UNCHANGED <<nextTicket, myTicket>>

Stutter ==
  /\\ nextTicket = MaxTicket
  /\\ serving = MaxTicket
  /\\ UNCHANGED <<nextTicket, serving, myTicket, pc>>

Next == (\\E t \\in Threads : TakeTicket(t) \\/ EnterCS(t) \\/ LeaveCS(t)) \\/ Stutter

MutualExclusion ==
  \\A a, b \\in Threads : (pc[a] = "cs" /\\ pc[b] = "cs") => a = b
====`,
    cfg: `CONSTANTS
  Threads = {t1, t2, t3}
  MaxTicket = 3
INIT Init
NEXT Next
INVARIANT MutualExclusion`
  },
  {
    id: "bounded-queue",
    category: "Concurrency & Locks",
    name: "Bounded producer-consumer queue",
    note: "Adapted from examples/fast-suite/Queue: FIFO queue with bounded capacity.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE BoundedQueue ----
EXTENDS Naturals, Sequences
CONSTANTS Items, Capacity, MaxRecv
VARIABLES queue, received

Init ==
  /\\ queue = <<>>
  /\\ received = <<>>

Produce(item) ==
  /\\ Len(queue) < Capacity
  /\\ Len(received) + Len(queue) < MaxRecv
  /\\ queue' = Append(queue, item)
  /\\ UNCHANGED received

Consume ==
  /\\ queue # <<>>
  /\\ received' = Append(received, Head(queue))
  /\\ queue' = Tail(queue)

Done ==
  /\\ queue = <<>>
  /\\ Len(received) = MaxRecv
  /\\ UNCHANGED <<queue, received>>

Next == (\\E item \\in Items : Produce(item)) \\/ Consume \\/ Done

TypeOK ==
  /\\ queue \\in Seq(Items)
  /\\ Len(queue) <= Capacity
  /\\ Len(received) <= MaxRecv
====`,
    cfg: `CONSTANTS
  Items = {"a", "b"}
  Capacity = 2
  MaxRecv = 3
INIT Init
NEXT Next
INVARIANT TypeOK`
  },

  // ---- Distributed Consensus & Transactions ----
  {
    id: "two-phase-commit",
    category: "Distributed Consensus & Transactions",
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
    id: "tpc-buggy",
    category: "Distributed Consensus & Transactions",
    name: "Two-phase commit (premature commit bug)",
    note: "Coordinator commits as soon as any single participant prepares, breaking atomicity.",
    hint: "Change prepared # {} in Commit to prepared = Participants.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE TwoPhaseBuggy ----
CONSTANT Participants
VARIABLES pState, cState, prepared, msgs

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

Refuse(p) ==
  /\\ pState[p] = "working"
  /\\ pState' = [pState EXCEPT ![p] = "aborted"]
  /\\ UNCHANGED <<cState, prepared, msgs>>

RecvPrepared(p) ==
  /\\ cState = "init"
  /\\ [type |-> "prepared", from |-> p] \\in msgs
  /\\ prepared' = prepared \\cup {p}
  /\\ UNCHANGED <<pState, cState, msgs>>

\\* Bug: commits when prepared is non-empty instead of waiting for all participants.
Commit ==
  /\\ cState = "init"
  /\\ prepared # {}
  /\\ cState' = "committed"
  /\\ msgs' = msgs \\cup {[type |-> "commit"]}
  /\\ UNCHANGED <<pState, prepared>>

RecvCommit(p) ==
  /\\ [type |-> "commit"] \\in msgs
  /\\ pState[p] = "prepared"
  /\\ pState' = [pState EXCEPT ![p] = "committed"]
  /\\ UNCHANGED <<cState, prepared, msgs>>

Next ==
  \\/ Commit
  \\/ \\E p \\in Participants : Prepare(p) \\/ Refuse(p) \\/ RecvPrepared(p) \\/ RecvCommit(p)

Consistent ==
  \\A p, q \\in Participants : ~(pState[p] = "committed" /\\ pState[q] = "aborted")
====`,
    cfg: `CONSTANT Participants = {p1, p2}
INIT Init
NEXT Next
INVARIANT Consistent
CHECK_DEADLOCK FALSE`
  },
  {
    id: "paxos-voting",
    category: "Distributed Consensus & Transactions",
    name: "Single-decree Paxos (Voting)",
    note: "Adapted from Lamport's PaxosHowToWinATuringAward: quorum intersection guarantees agreement.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE PaxosVoting ----
EXTENDS Integers, FiniteSets
CONSTANTS Acceptors, Values, MaxBallot
VARIABLES maxBal, votes

Ballots == 0..MaxBallot
Quorums == {Q \\in SUBSET Acceptors : 2 * Cardinality(Q) > Cardinality(Acceptors)}

Init ==
  /\\ maxBal = [a \\in Acceptors |-> -1]
  /\\ votes  = [a \\in Acceptors |-> {}]

VotedFor(a, b, v) == <<b, v>> \\in votes[a]

DidNotVoteIn(a, b) == \\A v \\in Values : ~VotedFor(a, b, v)

SafeAt(b, v) ==
  \\E Q \\in Quorums :
    /\\ \\A a \\in Q : maxBal[a] >= b
    /\\ \\/ \\A a \\in Q : \\A c \\in 0..(b - 1) : DidNotVoteIn(a, c)
       \\/ \\E c \\in 0..(b - 1) :
            /\\ \\E a \\in Q : VotedFor(a, c, v)
            /\\ \\A a \\in Q : \\A d \\in (c + 1)..(b - 1) : DidNotVoteIn(a, d)

IncreaseMaxBal(a, b) ==
  /\\ b > maxBal[a]
  /\\ maxBal' = [maxBal EXCEPT ![a] = b]
  /\\ UNCHANGED votes

VoteFor(a, b, v) ==
  /\\ maxBal[a] <= b
  /\\ \\A vt \\in votes[a] : vt[1] # b
  /\\ \\A c \\in Acceptors : \\A w \\in Values : VotedFor(c, b, w) => w = v
  /\\ SafeAt(b, v)
  /\\ votes' = [votes EXCEPT ![a] = @ \\cup {<<b, v>>}]
  /\\ maxBal' = [maxBal EXCEPT ![a] = b]

Next ==
  \\E a \\in Acceptors, b \\in Ballots :
    IncreaseMaxBal(a, b) \\/ (\\E v \\in Values : VoteFor(a, b, v))

Chosen(v) == \\E b \\in Ballots, Q \\in Quorums : \\A a \\in Q : VotedFor(a, b, v)
Agreement == \\A v1, v2 \\in Values : (Chosen(v1) /\\ Chosen(v2)) => v1 = v2
====`,
    cfg: `CONSTANTS
  Acceptors = {a1, a2, a3}
  Values = {v1, v2}
  MaxBallot = 1
INIT Init
NEXT Next
INVARIANT Agreement
CHECK_DEADLOCK FALSE`
  },
  {
    id: "leader-election",
    category: "Distributed Consensus & Transactions",
    name: "Quorum leader election",
    note: "Each server votes at most once per term, so at most one leader can be elected per term.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE LeaderElection ----
EXTENDS Naturals, FiniteSets
CONSTANTS Servers, MaxTerm
VARIABLES term, votedFor, role, votesGranted

Terms == 1..MaxTerm
Quorums == {Q \\in SUBSET Servers : 2 * Cardinality(Q) > Cardinality(Servers)}

Init ==
  /\\ term = [s \\in Servers |-> 1]
  /\\ votedFor = [s \\in Servers |-> "none"]
  /\\ role = [s \\in Servers |-> "follower"]
  /\\ votesGranted = [s \\in Servers |-> {}]

StartElection(s) ==
  /\\ role[s] = "follower"
  /\\ term[s] < MaxTerm
  /\\ term' = [term EXCEPT ![s] = @ + 1]
  /\\ role' = [role EXCEPT ![s] = "candidate"]
  /\\ votedFor' = [votedFor EXCEPT ![s] = s]
  /\\ votesGranted' = [votesGranted EXCEPT ![s] = {s}]

GrantVote(v, c) ==
  /\\ role[c] = "candidate"
  /\\ term[v] <= term[c]
  /\\ (term[v] < term[c] \\/ votedFor[v] \\in {"none", c})
  /\\ term' = [term EXCEPT ![v] = term[c]]
  /\\ votedFor' = [votedFor EXCEPT ![v] = c]
  /\\ role' = [role EXCEPT ![v] = IF term[v] < term[c] THEN "follower" ELSE @]
  /\\ votesGranted' = [votesGranted EXCEPT ![c] = @ \\cup {v}]

BecomeLeader(c) ==
  /\\ role[c] = "candidate"
  /\\ votesGranted[c] \\in Quorums
  /\\ role' = [role EXCEPT ![c] = "leader"]
  /\\ UNCHANGED <<term, votedFor, votesGranted>>

Next ==
  \\E s \\in Servers :
    StartElection(s) \\/ BecomeLeader(s) \\/ (\\E c \\in Servers : GrantVote(s, c))

OneLeaderPerTerm ==
  \\A a, b \\in Servers :
    (role[a] = "leader" /\\ role[b] = "leader" /\\ term[a] = term[b]) => a = b
====`,
    cfg: `CONSTANTS
  Servers = {s1, s2, s3}
  MaxTerm = 2
INIT Init
NEXT Next
INVARIANT OneLeaderPerTerm
CHECK_DEADLOCK FALSE`
  },

  // ---- Liveness & Fairness ----
  {
    id: "starvation",
    category: "Liveness & Fairness",
    name: "Lock starvation",
    note: "Weak fairness on Next isn't enough: one process can wait forever while the other repeats.",
    hint: "Replace WF_vars(Next) with \\A p \\in Procs : SF_vars(Enter(p)) /\\ WF_vars(Leave(p)).",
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
    id: "starvation-fixed",
    category: "Liveness & Fairness",
    name: "Fair lock (strong fairness)",
    note: "Per-process strong fairness on Enter(p) guarantees every waiting process enters.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE FairLock ----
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

Spec ==
  /\\ Init
  /\\ [][Next]_vars
  /\\ \\A p \\in Procs : SF_vars(Enter(p)) /\\ WF_vars(Leave(p))

NoStarvation == \\A p \\in Procs : pc[p] = "waiting" ~> pc[p] = "critical"
====`,
    cfg: `SPECIFICATION Spec
PROPERTY NoStarvation`
  },
  {
    id: "channel-delivery",
    category: "Liveness & Fairness",
    name: "Reliable channel delivery",
    note: "Under weak fairness on Deliver and Ack, every sent message is eventually acknowledged.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE ChannelDelivery ----
EXTENDS Naturals
CONSTANT MaxId
VARIABLES sent, inFlight, acked

vars == <<sent, inFlight, acked>>

Init == sent = 0 /\\ inFlight = {} /\\ acked = {}

Send ==
  /\\ sent < MaxId
  /\\ sent' = sent + 1
  /\\ inFlight' = inFlight \\cup {sent + 1}
  /\\ UNCHANGED acked

Deliver(m) ==
  /\\ m \\in inFlight
  /\\ inFlight' = inFlight \\ {m}
  /\\ acked' = acked \\cup {m}
  /\\ UNCHANGED sent

Next == Send \\/ (\\E m \\in 1..MaxId : Deliver(m))

Spec == Init /\\ [][Next]_vars /\\ \\A m \\in 1..MaxId : WF_vars(Deliver(m))

EventuallyAcked == \\A m \\in 1..MaxId : (m \\in inFlight) ~> (m \\in acked)
====`,
    cfg: `CONSTANT MaxId = 3
SPECIFICATION Spec
PROPERTY EventuallyAcked
CHECK_DEADLOCK FALSE`
  },
  {
    id: "alternating-bit",
    category: "Liveness & Fairness",
    name: "Alternating bit protocol",
    note: "Retransmission over a lossy wire still guarantees every message arrives in order.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE AlternatingBit ----
EXTENDS Naturals
CONSTANT MaxMsg
VARIABLES sendSeq, recvSeq, wire, ackWire

vars == <<sendSeq, recvSeq, wire, ackWire>>

EmptyWire == [has |-> FALSE, bit |-> 0, val |-> 0]
EmptyAck  == [has |-> FALSE, bit |-> 0]

Init == sendSeq = 0 /\\ recvSeq = 0 /\\ wire = EmptyWire /\\ ackWire = EmptyAck

Send ==
  /\\ sendSeq < MaxMsg
  /\\ wire' = [has |-> TRUE, bit |-> sendSeq % 2, val |-> sendSeq]
  /\\ UNCHANGED <<sendSeq, recvSeq, ackWire>>

DropMsg ==
  /\\ wire.has
  /\\ wire' = EmptyWire
  /\\ UNCHANGED <<sendSeq, recvSeq, ackWire>>

Recv ==
  /\\ wire.has
  /\\ wire.bit = recvSeq % 2
  /\\ recvSeq' = recvSeq + 1
  /\\ ackWire' = [has |-> TRUE, bit |-> wire.bit]
  /\\ wire' = EmptyWire
  /\\ UNCHANGED sendSeq

RecvDup ==
  /\\ wire.has
  /\\ wire.bit # recvSeq % 2
  /\\ ackWire' = [has |-> TRUE, bit |-> wire.bit]
  /\\ wire' = EmptyWire
  /\\ UNCHANGED <<sendSeq, recvSeq>>

RecvAck ==
  /\\ ackWire.has
  /\\ sendSeq' = IF ackWire.bit = sendSeq % 2 THEN sendSeq + 1 ELSE sendSeq
  /\\ ackWire' = EmptyAck
  /\\ UNCHANGED <<recvSeq, wire>>

Next == Send \\/ DropMsg \\/ Recv \\/ RecvDup \\/ RecvAck

Spec ==
  /\\ Init
  /\\ [][Next]_vars
  /\\ WF_vars(Send)
  /\\ SF_vars(Recv)
  /\\ SF_vars(RecvDup)
  /\\ WF_vars(RecvAck)

InOrder == recvSeq \\in {sendSeq, sendSeq + 1}
AllDelivered == <>(sendSeq = MaxMsg /\\ recvSeq = MaxMsg)
====`,
    cfg: `CONSTANT MaxMsg = 3
SPECIFICATION Spec
INVARIANT InOrder
PROPERTY AllDelivered
CHECK_DEADLOCK FALSE`
  },

  // ---- PlusCal ----
  {
    id: "pluscal-peterson",
    category: "PlusCal",
    name: "Peterson's mutex (PlusCal)",
    note: "Two-process mutual exclusion written in PlusCal C-syntax.",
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
    id: "pluscal-naive-lock",
    category: "PlusCal",
    name: "Naive flag lock (PlusCal bug)",
    note: "Checking the other flag before raising your own lets both processes enter cs.",
    hint: "Raise flag[self] := TRUE before the await, and add a turn tie-breaker as in Peterson's mutex.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE NaiveLock ----
EXTENDS Naturals

(* --algorithm NaiveLock {
  variable flag = [i \\in {0, 1} |-> FALSE];
  process (P \\in {0, 1})
  {
    loop: while (TRUE) {
      check: await flag[1 - self] = FALSE;
      raise: flag[self] := TRUE;
      cs:    skip;
      drop:  flag[self] := FALSE;
    }
  }
} *)

MutualExclusion == ~(pc[0] = "cs" /\\ pc[1] = "cs")
====`,
    cfg: `SPECIFICATION Spec
INVARIANT MutualExclusion`
  },
  {
    id: "pluscal-euclid",
    category: "PlusCal",
    name: "Euclid's GCD (PlusCal P-syntax)",
    note: "P-syntax algorithm computing gcd(12, 8) and verifying the final value.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE EuclidGCD ----
EXTENDS Naturals

(* --algorithm EuclidGCD
variables x = 12, y = 8;
begin
  Loop:
    while x # y do
      if x > y then
        x := x - y;
      else
        y := y - x;
      end if;
    end while;
end algorithm; *)

CorrectResult == (pc = "Done") => (x = 4 /\\ y = 4)
====`,
    cfg: `SPECIFICATION Spec
INVARIANT CorrectResult
CHECK_DEADLOCK FALSE`
  },
  {
    id: "pluscal-bank",
    category: "PlusCal",
    name: "Concurrent ATM overdraft (PlusCal)",
    note: "Two ATMs check the balance and withdraw in separate steps, causing a negative balance.",
    hint: "Remove the deduct: label so the balance check and subtraction happen in one atomic step.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE BankATM ----
EXTENDS Integers

(* --algorithm BankATM {
  variable balance = 10;
  process (ATM \\in {1, 2})
  variable amt = 7;
  {
    check:
      if (balance >= amt) {
        deduct: balance := balance - amt;
      }
  }
} *)

NoOverdraft == balance >= 0
====`,
    cfg: `SPECIFICATION Spec
INVARIANT NoOverdraft
CHECK_DEADLOCK FALSE`
  },

  // ---- Symbolic & Auto-Symmetry ----
  {
    id: "symbolic-bank",
    category: "Symbolic & Auto-Symmetry",
    name: "Bank transfers (10^9 domain, Symbolic)",
    note: "Too many states to enumerate. Symbolic k-induction proves conservation at k = 0.",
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
    id: "symbolic-token-bucket",
    category: "Symbolic & Auto-Symmetry",
    name: "Token bucket rate limiter (Symbolic)",
    note: "Symbolic checking proves the bucket stays within [0, 1000000] without enumerating states.",
    deadlock: false,
    symbolic: true,
    symmetry: false,
    tla: `---- MODULE TokenBucket ----
EXTENDS Integers
VARIABLE tokens

Cap == 1000000

Init == tokens \\in 0..Cap

Refill ==
  \\E n \\in 1..1000 :
    tokens' = IF tokens + n <= Cap THEN tokens + n ELSE Cap

Consume ==
  \\E cost \\in 1..500 :
    /\\ tokens >= cost
    /\\ tokens' = tokens - cost

Next == Refill \\/ Consume \\/ UNCHANGED tokens

InRange == tokens >= 0 /\\ tokens <= Cap
====`,
    cfg: `INIT Init
NEXT Next
INVARIANT InRange`
  },
  {
    id: "symbolic-overflow",
    category: "Symbolic & Auto-Symmetry",
    name: "Unsafe accumulator (Symbolic BMC bug)",
    note: "Symbolic bounded model checking finds an overflow across a 1,000,000-element domain.",
    hint: "Tighten the Step guard from x <= 800000 to x <= 650000 so x + 350000 never exceeds 1000000.",
    deadlock: false,
    symbolic: true,
    symmetry: false,
    tla: `---- MODULE UnsafeAccum ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Step ==
  /\\ x <= 800000
  /\\ x' = x + 350000

Next == Step \\/ UNCHANGED x

WithinCap == x <= 1000000
====`,
    cfg: `INIT Init
NEXT Next
INVARIANT WithinCap`
  },
  {
    id: "auto-symmetry",
    category: "Symbolic & Auto-Symmetry",
    name: "Quorum votes (Auto-Symmetry)",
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
  },
  {
    id: "auto-symmetry-locks",
    category: "Symbolic & Auto-Symmetry",
    name: "Distributed lock server (Auto-Symmetry)",
    note: "Five symmetric clients contend for a single lock; Auto-Symmetry collapses permutations.",
    deadlock: false,
    symbolic: false,
    symmetry: true,
    tla: `---- MODULE SymLockServer ----
CONSTANT Clients
VARIABLES clientState, lockHolder

Init ==
  /\\ clientState = [c \\in Clients |-> "idle"]
  /\\ lockHolder = "none"

Request(c) ==
  /\\ clientState[c] = "idle"
  /\\ clientState' = [clientState EXCEPT ![c] = "waiting"]
  /\\ UNCHANGED lockHolder

Grant(c) ==
  /\\ clientState[c] = "waiting"
  /\\ lockHolder = "none"
  /\\ lockHolder' = c
  /\\ clientState' = [clientState EXCEPT ![c] = "holding"]

Release(c) ==
  /\\ clientState[c] = "holding"
  /\\ lockHolder = c
  /\\ lockHolder' = "none"
  /\\ clientState' = [clientState EXCEPT ![c] = "idle"]

Next == \\E c \\in Clients : Request(c) \\/ Grant(c) \\/ Release(c)

MutualExclusion ==
  \\A a, b \\in Clients : (clientState[a] = "holding" /\\ clientState[b] = "holding") => a = b
====`,
    cfg: `CONSTANT Clients = {c1, c2, c3, c4, c5}
INIT Init
NEXT Next
INVARIANT MutualExclusion`
  },

  // ---- Real-World Protocols ----
  {
    id: "ewd998",
    category: "Real-World Protocols",
    name: "EWD998 termination detection",
    note: "Adapted from examples/tlaplus-examples/ewd998: Dijkstra's token-ring termination detector.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE EWD998Small ----
EXTENDS Integers
CONSTANT N

Node == 0..(N - 1)
Color == {"white", "black"}

VARIABLES active, color, counter, pending, token

Init ==
  /\\ active \\in [Node -> BOOLEAN]
  /\\ color = [i \\in Node |-> "white"]
  /\\ counter = [i \\in Node |-> 0]
  /\\ pending = [i \\in Node |-> 0]
  /\\ token = [pos |-> 0, q |-> 0, color |-> "black"]

InitiateProbe ==
  /\\ token.pos = 0
  /\\ (token.color = "black" \\/ color[0] = "black" \\/ counter[0] + token.q > 0)
  /\\ token' = [pos |-> N - 1, q |-> 0, color |-> "white"]
  /\\ color' = [color EXCEPT ![0] = "white"]
  /\\ UNCHANGED <<active, counter, pending>>

PassToken(i) ==
  /\\ ~active[i]
  /\\ token.pos = i
  /\\ token' = [pos |-> i - 1, q |-> token.q + counter[i],
               color |-> IF color[i] = "black" THEN "black" ELSE token.color]
  /\\ color' = [color EXCEPT ![i] = "white"]
  /\\ UNCHANGED <<active, counter, pending>>

SendMsg(i) ==
  /\\ active[i]
  /\\ counter[i] < 1
  /\\ counter' = [counter EXCEPT ![i] = @ + 1]
  /\\ \\E j \\in Node \\ {i} : pending' = [pending EXCEPT ![j] = @ + 1]
  /\\ UNCHANGED <<active, color, token>>

RecvMsg(i) ==
  /\\ pending[i] > 0
  /\\ pending' = [pending EXCEPT ![i] = @ - 1]
  /\\ counter' = [counter EXCEPT ![i] = @ - 1]
  /\\ color' = [color EXCEPT ![i] = "black"]
  /\\ active' = [active EXCEPT ![i] = TRUE]
  /\\ UNCHANGED token

Deactivate(i) ==
  /\\ active[i]
  /\\ active' = [active EXCEPT ![i] = FALSE]
  /\\ UNCHANGED <<color, counter, pending, token>>

Next ==
  \\/ InitiateProbe
  \\/ \\E i \\in Node \\ {0} : PassToken(i)
  \\/ \\E i \\in Node : SendMsg(i) \\/ RecvMsg(i) \\/ Deactivate(i)

TerminationDetected ==
  token.pos = 0 /\\ token.color = "white" /\\ token.q + counter[0] = 0 /\\ color[0] = "white" /\\ ~active[0]

Terminated == \\A i \\in Node : ~active[i] /\\ pending[i] = 0

Safety == TerminationDetected => Terminated
====`,
    cfg: `CONSTANT N = 2
INIT Init
NEXT Next
INVARIANT Safety
CHECK_DEADLOCK FALSE`
  },
  {
    id: "lamport-mutex",
    category: "Real-World Protocols",
    name: "Lamport's logical-clock mutex",
    note: "Adapted from examples/tlaplus-examples/lamport_mutex: 1978 distributed mutual exclusion.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE LamportMutexSmall ----
EXTENDS Naturals, Sequences
CONSTANTS N, MaxClock

Proc == 1..N

VARIABLES clock, req, ack, network, crit

Init ==
  /\\ clock = [p \\in Proc |-> 1]
  /\\ req = [p \\in Proc |-> [q \\in Proc |-> 0]]
  /\\ ack = [p \\in Proc |-> {}]
  /\\ network = [p \\in Proc |-> [q \\in Proc |-> <<>>]]
  /\\ crit = {}

Beats(p, q) ==
  req[p][q] = 0 \\/ req[p][p] < req[p][q] \\/ (req[p][p] = req[p][q] /\\ p < q)

Broadcast(s, m) ==
  [r \\in Proc |-> IF s = r THEN network[s][r] ELSE Append(network[s][r], m)]

Request(p) ==
  /\\ req[p][p] = 0
  /\\ clock[p] <= MaxClock
  /\\ req' = [req EXCEPT ![p][p] = clock[p]]
  /\\ network' = [network EXCEPT ![p] = Broadcast(p, [type |-> "req", clock |-> clock[p]])]
  /\\ ack' = [ack EXCEPT ![p] = {p}]
  /\\ UNCHANGED <<clock, crit>>

ReceiveRequest(p, q) ==
  /\\ network[q][p] # <<>>
  /\\ LET m == Head(network[q][p])
     IN /\\ m.type = "req"
        /\\ req' = [req EXCEPT ![p][q] = m.clock]
        /\\ clock' = [clock EXCEPT ![p] = IF m.clock > clock[p] THEN m.clock + 1 ELSE @ + 1]
        /\\ network' = [network EXCEPT ![q][p] = Tail(@),
                                      ![p][q] = Append(@, [type |-> "ack", clock |-> 0])]
        /\\ UNCHANGED <<ack, crit>>

ReceiveAck(p, q) ==
  /\\ network[q][p] # <<>>
  /\\ Head(network[q][p]).type = "ack"
  /\\ ack' = [ack EXCEPT ![p] = @ \\cup {q}]
  /\\ network' = [network EXCEPT ![q][p] = Tail(@)]
  /\\ UNCHANGED <<clock, req, crit>>

Enter(p) ==
  /\\ p \\notin crit
  /\\ ack[p] = Proc
  /\\ \\A q \\in Proc \\ {p} : Beats(p, q)
  /\\ crit' = crit \\cup {p}
  /\\ UNCHANGED <<clock, req, ack, network>>

Exit(p) ==
  /\\ p \\in crit
  /\\ crit' = crit \\ {p}
  /\\ network' = [network EXCEPT ![p] = Broadcast(p, [type |-> "rel", clock |-> 0])]
  /\\ req' = [req EXCEPT ![p][p] = 0]
  /\\ ack' = [ack EXCEPT ![p] = {}]
  /\\ UNCHANGED clock

ReceiveRelease(p, q) ==
  /\\ network[q][p] # <<>>
  /\\ Head(network[q][p]).type = "rel"
  /\\ req' = [req EXCEPT ![p][q] = 0]
  /\\ network' = [network EXCEPT ![q][p] = Tail(@)]
  /\\ UNCHANGED <<clock, ack, crit>>

Next ==
  \\E p \\in Proc :
    \\/ Request(p) \\/ Enter(p) \\/ Exit(p)
    \\/ \\E q \\in Proc \\ {p} : ReceiveRequest(p, q) \\/ ReceiveAck(p, q) \\/ ReceiveRelease(p, q)

ClockConstraint == \\A p \\in Proc : clock[p] <= MaxClock

MutualExclusion == \\A p, q \\in crit : p = q
====`,
    cfg: `CONSTANTS
  N = 2
  MaxClock = 2
INIT Init
NEXT Next
CONSTRAINT ClockConstraint
INVARIANT MutualExclusion
CHECK_DEADLOCK FALSE`
  },
  {
    id: "span-tree",
    category: "Real-World Protocols",
    name: "Distributed spanning tree",
    note: "Adapted from examples/tlaplus-examples/SpanningTree: converges to a rooted spanning tree.",
    deadlock: false,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE SpanTreeSmall ----
EXTENDS Integers, FiniteSets
CONSTANTS Nodes, Edges, Root, MaxDist

Nbrs(n) == {m \\in Nodes : {m, n} \\in Edges}

VARIABLES mom, dist
vars == <<mom, dist>>

Init ==
  /\\ mom = [n \\in Nodes |-> n]
  /\\ dist = [n \\in Nodes |-> IF n = Root THEN 0 ELSE MaxDist]

Relax(n, m) ==
  /\\ m \\in Nbrs(n)
  /\\ dist[m] + 1 < dist[n]
  /\\ dist' = [dist EXCEPT ![n] = dist[m] + 1]
  /\\ mom'  = [mom  EXCEPT ![n] = m]

Next == \\E n, m \\in Nodes : Relax(n, m)

Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)

TypeOK == mom \\in [Nodes -> Nodes] /\\ dist \\in [Nodes -> 0..MaxDist]

TreeConverged ==
  \\A n \\in Nodes :
    n = Root \\/ (mom[n] \\in Nbrs(n) /\\ dist[n] = dist[mom[n]] + 1)

EventuallyConverged == <>TreeConverged
====`,
    cfg: `CONSTANTS
  Nodes = {a, b, c, d}
  Edges = {{a, b}, {b, c}, {c, d}, {a, d}}
  Root = a
  MaxDist = 4
SPECIFICATION Spec
INVARIANT TypeOK
PROPERTY EventuallyConverged
CHECK_DEADLOCK FALSE`
  },
  {
    id: "barrier-sync",
    category: "Real-World Protocols",
    name: "Reusable thread barrier",
    note: "Adapted from examples/tlaplus-examples/barriers: no thread leaves until every thread arrives.",
    deadlock: true,
    symbolic: false,
    symmetry: false,
    tla: `---- MODULE BarrierSync ----
EXTENDS Integers
CONSTANT N
VARIABLE pc

vars == <<pc>>
ProcSet == 1..N

Init == pc = [p \\in ProcSet |-> "arriving"]

Arrive(p) ==
  /\\ pc[p] = "arriving"
  /\\ pc' = [pc EXCEPT ![p] = "waiting"]

ReleaseAll ==
  /\\ \\A p \\in ProcSet : pc[p] = "waiting"
  /\\ pc' = [p \\in ProcSet |-> "arriving"]

Next == (\\E p \\in ProcSet : Arrive(p)) \\/ ReleaseAll

Spec == Init /\\ [][Next]_vars

TypeOK == pc \\in [ProcSet -> {"arriving", "waiting"}]

NoEarlyRelease ==
  [][\\A p, q \\in ProcSet : (pc[p] = "arriving" /\\ pc[q] = "waiting") => pc'[q] = "waiting"]_vars
====`,
    cfg: `CONSTANT N = 3
SPECIFICATION Spec
INVARIANT TypeOK
PROPERTY NoEarlyRelease`
  }
];
