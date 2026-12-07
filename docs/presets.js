// Curated TLA+ and PlusCal examples for the tiger-tla playground.
export const PRESET_GROUPS = [
  {
    "id": "basics",
    "label": "First 60 seconds"
  },
  {
    "id": "concurrency",
    "label": "Concurrency and locks"
  },
  {
    "id": "protocols",
    "label": "Distributed protocols"
  },
  {
    "id": "liveness",
    "label": "Liveness and fairness"
  },
  {
    "id": "pluscal",
    "label": "PlusCal"
  },
  {
    "id": "proofs",
    "label": "Proofs and reductions"
  },
  {
    "id": "real-world",
    "label": "Real-world protocols"
  }
];

export const PRESETS = [
  {
    "id": "diehard",
    "name": "Die Hard water jugs",
    "group": "basics",
    "note": "The invariant says 4 gallons is impossible. The trace that breaks it is the shortest solution.",
    "tla": "---- MODULE DieHard ----\nEXTENDS Naturals\nVARIABLES small, big\n\nInit == small = 0 /\\ big = 0\n\nFillSmall  == small' = 3 /\\ big' = big\nFillBig    == big' = 5 /\\ small' = small\nEmptySmall == small' = 0 /\\ big' = big\nEmptyBig   == big' = 0 /\\ small' = small\n\nSmallToBig ==\n  IF small + big <= 5\n  THEN big' = small + big /\\ small' = 0\n  ELSE big' = 5 /\\ small' = small - (5 - big)\n\nBigToSmall ==\n  IF small + big <= 3\n  THEN small' = small + big /\\ big' = 0\n  ELSE small' = 3 /\\ big' = big - (3 - small)\n\nNext ==\n  \\/ FillSmall \\/ FillBig \\/ EmptySmall \\/ EmptyBig\n  \\/ SmallToBig \\/ BigToSmall\n\nNotSolved == big # 4\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT NotSolved",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "river",
    "name": "River crossing",
    "group": "basics",
    "note": "Only ten safe states exist. The trace ferries the goat first and brings it back once.",
    "tla": "---- MODULE RiverCrossing ----\n\\* A farmer ferries a wolf, a goat and a cabbage across a river. The boat holds\n\\* the farmer and at most one passenger. Left alone, the wolf eats the goat and\n\\* the goat eats the cabbage.\nItems == {\"wolf\", \"goat\", \"cabbage\"}\n\nVARIABLES farmer, left   \\* the farmer's bank, and the items on the left bank\n\nInit == farmer = \"left\" /\\ left = Items\n\nOther(side) == IF side = \"left\" THEN \"right\" ELSE \"left\"\n\n\\* The bank the farmer is not on must be safe.\nSafe(f, l) ==\n  LET alone == IF f = \"left\" THEN Items \\ l ELSE l\n  IN  /\\ ~({\"wolf\", \"goat\"} \\subseteq alone)\n      /\\ ~({\"goat\", \"cabbage\"} \\subseteq alone)\n\nCrossAlone ==\n  /\\ farmer' = Other(farmer)\n  /\\ left' = left\n  /\\ Safe(farmer', left')\n\nCarry(x) ==\n  /\\ x \\in (IF farmer = \"left\" THEN left ELSE Items \\ left)\n  /\\ farmer' = Other(farmer)\n  /\\ left' = IF farmer = \"left\" THEN left \\ {x} ELSE left \\cup {x}\n  /\\ Safe(farmer', left')\n\nNext == CrossAlone \\/ \\E x \\in Items : Carry(x)\n\nNotSolved == ~(farmer = \"right\" /\\ left = {})\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT NotSolved",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "traffic-light",
    "name": "Traffic light intersection",
    "group": "basics",
    "note": "Two perpendicular lights alternate safely so both directions are never green at once.",
    "tla": "---- MODULE TrafficLight ----\nVARIABLES ns, ew\n\nColors == {\"red\", \"yellow\", \"green\"}\n\nInit == ns = \"green\" /\\ ew = \"red\"\n\nNSYellow == ns = \"green\"  /\\ ns' = \"yellow\" /\\ UNCHANGED ew\nNSRed    == ns = \"yellow\" /\\ ns' = \"red\"    /\\ ew' = \"green\"\nEWYellow == ew = \"green\"  /\\ ew' = \"yellow\" /\\ UNCHANGED ns\nEWRed    == ew = \"yellow\" /\\ ew' = \"red\"    /\\ ns' = \"green\"\n\nNext == NSYellow \\/ NSRed \\/ EWYellow \\/ EWRed\n\nTypeOK == ns \\in Colors /\\ ew \\in Colors\nNeverBothGreen == ~(ns = \"green\" /\\ ew = \"green\")\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT NeverBothGreen",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "bounded-counter",
    "name": "Bounded counter (off-by-one)",
    "group": "basics",
    "note": "An off-by-one guard lets the counter exceed Max by 1.",
    "tla": "---- MODULE BoundedCounter ----\nEXTENDS Naturals\nCONSTANT Max\nVARIABLE count\n\nInit == count = 0\n\nInc ==\n  /\\ count <= Max\n  /\\ count' = count + 1\n\nDec ==\n  /\\ count > 0\n  /\\ count' = count - 1\n\nNext == Inc \\/ Dec\n\nInBounds == count <= Max\n====",
    "cfg": "CONSTANT Max = 3\nINIT Init\nNEXT Next\nINVARIANT InBounds",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "hanoi",
    "name": "Tower of Hanoi",
    "group": "basics",
    "note": "Three disks on three pegs, drawn as three linked triangles. The trace is the 7-move solution.",
    "tla": "---- MODULE Hanoi ----\nEXTENDS Naturals, Sequences\nCONSTANT N\nVARIABLE peg\n\nPegs == {1, 2, 3}\nDisks == 1..N\n\nInit == peg = [p \\in Pegs |-> IF p = 1 THEN [i \\in 1..N |-> i] ELSE <<>>]\n\nCanMove(from, to) ==\n  /\\ from # to\n  /\\ peg[from] # <<>>\n  /\\ IF peg[to] = <<>> THEN TRUE ELSE Head(peg[from]) < Head(peg[to])\n\nMove(from, to) ==\n  /\\ CanMove(from, to)\n  /\\ peg' = [peg EXCEPT ![from] = Tail(@), ![to] = <<Head(peg[from])>> \\o @]\n\nNext == \\E a, b \\in Pegs : Move(a, b)\n\nLegalPegs ==\n  \\A p \\in Pegs : \\A i \\in 1..Len(peg[p]) :\n    \\A j \\in (i + 1)..Len(peg[p]) : peg[p][i] < peg[p][j]\n\nNotSolved == Len(peg[3]) # N\n====",
    "cfg": "CONSTANT N = 3\nINIT Init\nNEXT Next\nINVARIANT LegalPegs\nINVARIANT NotSolved",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "race",
    "name": "Lost update",
    "group": "concurrency",
    "note": "Both processes read 0 before either writes. Write counter + 1 instead of local[p] + 1 and it passes.",
    "tla": "---- MODULE LostUpdate ----\nEXTENDS Naturals\nCONSTANT Procs\nVARIABLES counter, pc, local\n\nInit ==\n  /\\ counter = 0\n  /\\ pc = [p \\in Procs |-> \"read\"]\n  /\\ local = [p \\in Procs |-> 0]\n\nRead(p) ==\n  /\\ pc[p] = \"read\"\n  /\\ local' = [local EXCEPT ![p] = counter]\n  /\\ pc' = [pc EXCEPT ![p] = \"write\"]\n  /\\ UNCHANGED counter\n\nWrite(p) ==\n  /\\ pc[p] = \"write\"\n  /\\ counter' = local[p] + 1\n  /\\ pc' = [pc EXCEPT ![p] = \"done\"]\n  /\\ UNCHANGED local\n\nDone ==\n  /\\ \\A p \\in Procs : pc[p] = \"done\"\n  /\\ UNCHANGED <<counter, pc, local>>\n\nNext ==\n  \\/ (\\E p \\in Procs : Read(p) \\/ Write(p))\n  \\/ Done\n\nNoLostUpdate ==\n  (\\A p \\in Procs : pc[p] = \"done\") => counter = 2\n====",
    "cfg": "CONSTANT Procs = {\"w1\", \"w2\"}\nINIT Init\nNEXT Next\nINVARIANT NoLostUpdate",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "philosophers",
    "name": "Dining philosophers",
    "group": "concurrency",
    "note": "Everyone takes the left fork first. Follow the trace to the state with no way out.",
    "tla": "---- MODULE DiningPhilosophers ----\nEXTENDS Naturals\n\nN == 3\nSeats == 0..(N - 1)\nLeft(s) == s\nRight(s) == (s + 1) % N\nFree == N\n\nVARIABLES state, fork\n\nInit ==\n  /\\ state = [s \\in Seats |-> \"thinking\"]\n  /\\ fork = [f \\in Seats |-> Free]\n\n\\* Everyone reaches for the left fork first, then the right one.\nTakeLeft(s) ==\n  /\\ state[s] = \"thinking\"\n  /\\ fork[Left(s)] = Free\n  /\\ fork' = [fork EXCEPT ![Left(s)] = s]\n  /\\ state' = [state EXCEPT ![s] = \"has_left\"]\n\nTakeRight(s) ==\n  /\\ state[s] = \"has_left\"\n  /\\ fork[Right(s)] = Free\n  /\\ fork' = [fork EXCEPT ![Right(s)] = s]\n  /\\ state' = [state EXCEPT ![s] = \"eating\"]\n\nPutDown(s) ==\n  /\\ state[s] = \"eating\"\n  /\\ fork' = [fork EXCEPT ![Left(s)] = Free, ![Right(s)] = Free]\n  /\\ state' = [state EXCEPT ![s] = \"thinking\"]\n\nNext == \\E s \\in Seats : TakeLeft(s) \\/ TakeRight(s) \\/ PutDown(s)\n====",
    "cfg": "INIT Init\nNEXT Next",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "mesi",
    "name": "MESI cache coherence",
    "group": "concurrency",
    "note": "Three caches share one line. Stop Write from invalidating the other copies and Coherent fails.",
    "tla": "---- MODULE Mesi ----\n\\* MESI cache coherence for one memory line shared by three caches.\n\\* M = modified, E = exclusive, S = shared, I = invalid.\nCaches == {\"c1\", \"c2\", \"c3\"}\n\nVARIABLE line\n\nInit == line = [c \\in Caches |-> \"I\"]\n\n\\* A read miss loads the line. Any other copy drops to shared.\nRead(c) ==\n  /\\ line[c] = \"I\"\n  /\\ line' = [d \\in Caches |->\n       IF d = c\n       THEN (IF \\A e \\in Caches : line[e] = \"I\" THEN \"E\" ELSE \"S\")\n       ELSE (IF line[d] = \"I\" THEN \"I\" ELSE \"S\")]\n\n\\* A write takes the line in modified state and invalidates every other copy.\nWrite(c) ==\n  /\\ line[c] # \"M\"\n  /\\ line' = [d \\in Caches |-> IF d = c THEN \"M\" ELSE \"I\"]\n\nEvict(c) ==\n  /\\ line[c] # \"I\"\n  /\\ line' = [line EXCEPT ![c] = \"I\"]\n\nNext == \\E c \\in Caches : Read(c) \\/ Write(c) \\/ Evict(c)\n\n\\* A modified or exclusive copy is the only copy.\nCoherent ==\n  \\A c, d \\in Caches :\n    (c # d /\\ line[c] \\in {\"M\", \"E\"}) => line[d] = \"I\"\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT Coherent",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "ticket-lock",
    "name": "FIFO ticket lock",
    "group": "concurrency",
    "note": "Three threads draw monotonically increasing tickets; mutual exclusion holds.",
    "tla": "---- MODULE TicketLock ----\nEXTENDS Naturals\nCONSTANTS Threads, MaxTicket\nVARIABLES nextTicket, serving, myTicket, pc\n\nInit ==\n  /\\ nextTicket = 0\n  /\\ serving = 0\n  /\\ myTicket = [t \\in Threads |-> 0]\n  /\\ pc = [t \\in Threads |-> \"idle\"]\n\nTakeTicket(t) ==\n  /\\ pc[t] = \"idle\"\n  /\\ nextTicket < MaxTicket\n  /\\ myTicket' = [myTicket EXCEPT ![t] = nextTicket]\n  /\\ nextTicket' = nextTicket + 1\n  /\\ pc' = [pc EXCEPT ![t] = \"waiting\"]\n  /\\ UNCHANGED serving\n\nEnterCS(t) ==\n  /\\ pc[t] = \"waiting\"\n  /\\ myTicket[t] = serving\n  /\\ pc' = [pc EXCEPT ![t] = \"cs\"]\n  /\\ UNCHANGED <<nextTicket, serving, myTicket>>\n\nLeaveCS(t) ==\n  /\\ pc[t] = \"cs\"\n  /\\ serving' = serving + 1\n  /\\ pc' = [pc EXCEPT ![t] = \"idle\"]\n  /\\ UNCHANGED <<nextTicket, myTicket>>\n\nStutter ==\n  /\\ nextTicket = MaxTicket\n  /\\ serving = MaxTicket\n  /\\ UNCHANGED <<nextTicket, serving, myTicket, pc>>\n\nNext == (\\E t \\in Threads : TakeTicket(t) \\/ EnterCS(t) \\/ LeaveCS(t)) \\/ Stutter\n\nMutualExclusion ==\n  \\A a, b \\in Threads : (pc[a] = \"cs\" /\\ pc[b] = \"cs\") => a = b\n====",
    "cfg": "CONSTANTS\n  Threads = {t1, t2, t3}\n  MaxTicket = 3\nINIT Init\nNEXT Next\nINVARIANT MutualExclusion",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "bounded-queue",
    "name": "Bounded producer-consumer queue",
    "group": "concurrency",
    "note": "FIFO producer-consumer queue with bounded capacity.",
    "tla": "---- MODULE BoundedQueue ----\nEXTENDS Naturals, Sequences\nCONSTANTS Items, Capacity, MaxRecv\nVARIABLES queue, received\n\nInit ==\n  /\\ queue = <<>>\n  /\\ received = <<>>\n\nProduce(item) ==\n  /\\ Len(queue) < Capacity\n  /\\ Len(received) + Len(queue) < MaxRecv\n  /\\ queue' = Append(queue, item)\n  /\\ UNCHANGED received\n\nConsume ==\n  /\\ queue # <<>>\n  /\\ received' = Append(received, Head(queue))\n  /\\ queue' = Tail(queue)\n\nDone ==\n  /\\ queue = <<>>\n  /\\ Len(received) = MaxRecv\n  /\\ UNCHANGED <<queue, received>>\n\nNext == (\\E item \\in Items : Produce(item)) \\/ Consume \\/ Done\n\nTypeOK ==\n  /\\ queue \\in Seq(Items)\n  /\\ Len(queue) <= Capacity\n  /\\ Len(received) <= MaxRecv\n====",
    "cfg": "CONSTANTS\n  Items = {\"a\", \"b\"}\n  Capacity = 2\n  MaxRecv = 3\nINIT Init\nNEXT Next\nINVARIANT TypeOK",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "two-phase-commit",
    "name": "Two-phase commit",
    "group": "protocols",
    "note": "No participant commits while another aborts. Let Commit fire before every vote is in to break it.",
    "tla": "---- MODULE TwoPhaseCommit ----\nCONSTANT Participants\n\nVARIABLES pState, cState, prepared, msgs\n\nvars == <<pState, cState, prepared, msgs>>\n\nInit ==\n  /\\ pState = [p \\in Participants |-> \"working\"]\n  /\\ cState = \"init\"\n  /\\ prepared = {}\n  /\\ msgs = {}\n\nPrepare(p) ==\n  /\\ pState[p] = \"working\"\n  /\\ pState' = [pState EXCEPT ![p] = \"prepared\"]\n  /\\ msgs' = msgs \\cup {[type |-> \"prepared\", from |-> p]}\n  /\\ UNCHANGED <<cState, prepared>>\n\n\\* A participant may also give up before preparing.\nRefuse(p) ==\n  /\\ pState[p] = \"working\"\n  /\\ pState' = [pState EXCEPT ![p] = \"aborted\"]\n  /\\ UNCHANGED <<cState, prepared, msgs>>\n\nRecvPrepared(p) ==\n  /\\ cState = \"init\"\n  /\\ [type |-> \"prepared\", from |-> p] \\in msgs\n  /\\ prepared' = prepared \\cup {p}\n  /\\ UNCHANGED <<pState, cState, msgs>>\n\nCommit ==\n  /\\ cState = \"init\"\n  /\\ prepared = Participants\n  /\\ cState' = \"committed\"\n  /\\ msgs' = msgs \\cup {[type |-> \"commit\"]}\n  /\\ UNCHANGED <<pState, prepared>>\n\nAbort ==\n  /\\ cState = \"init\"\n  /\\ cState' = \"aborted\"\n  /\\ msgs' = msgs \\cup {[type |-> \"abort\"]}\n  /\\ UNCHANGED <<pState, prepared>>\n\nRecvDecision(p) ==\n  \\/ /\\ [type |-> \"commit\"] \\in msgs\n     /\\ pState' = [pState EXCEPT ![p] = \"committed\"]\n     /\\ UNCHANGED <<cState, prepared, msgs>>\n  \\/ /\\ [type |-> \"abort\"] \\in msgs\n     /\\ pState[p] # \"committed\"\n     /\\ pState' = [pState EXCEPT ![p] = \"aborted\"]\n     /\\ UNCHANGED <<cState, prepared, msgs>>\n\nNext ==\n  \\/ Commit \\/ Abort\n  \\/ \\E p \\in Participants : Prepare(p) \\/ Refuse(p) \\/ RecvPrepared(p) \\/ RecvDecision(p)\n\n\\* No participant commits while another aborts.\nConsistent ==\n  \\A p, q \\in Participants : ~(pState[p] = \"committed\" /\\ pState[q] = \"aborted\")\n====",
    "cfg": "CONSTANT Participants = {p1, p2, p3}\nINIT Init\nNEXT Next\nINVARIANT Consistent\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "raft-election",
    "name": "Raft election split vote",
    "group": "protocols",
    "note": "All three nodes time out together, split the vote and start over. Nothing stops it repeating.",
    "tla": "---- MODULE RaftElection ----\nEXTENDS Naturals, FiniteSets\n\\* Leader election for one Raft term. A node that times out becomes a candidate\n\\* and votes for itself. If every node has voted and nobody has a majority, the\n\\* vote is split and the election starts over.\nNodes == {\"n1\", \"n2\", \"n3\"}\n\nVARIABLES role, votedFor\n\nvars == <<role, votedFor>>\n\nInit ==\n  /\\ role = [n \\in Nodes |-> \"follower\"]\n  /\\ votedFor = [n \\in Nodes |-> \"none\"]\n\nVotes(c) == {n \\in Nodes : votedFor[n] = c}\nMajority(c) == 2 * Cardinality(Votes(c)) > Cardinality(Nodes)\n\nTimeout(n) ==\n  /\\ role[n] = \"follower\" /\\ votedFor[n] = \"none\"\n  /\\ role' = [role EXCEPT ![n] = \"candidate\"]\n  /\\ votedFor' = [votedFor EXCEPT ![n] = n]\n\nGrant(n, c) ==\n  /\\ role[c] = \"candidate\" /\\ votedFor[n] = \"none\"\n  /\\ votedFor' = [votedFor EXCEPT ![n] = c]\n  /\\ UNCHANGED role\n\nWin(c) ==\n  /\\ role[c] = \"candidate\" /\\ Majority(c)\n  /\\ role' = [role EXCEPT ![c] = \"leader\"]\n  /\\ UNCHANGED votedFor\n\nSplitVote ==\n  /\\ \\A n \\in Nodes : votedFor[n] # \"none\"\n  /\\ \\A c \\in Nodes : ~Majority(c)\n  /\\ role' = [n \\in Nodes |-> \"follower\"]\n  /\\ votedFor' = [n \\in Nodes |-> \"none\"]\n\nNext ==\n  \\/ SplitVote\n  \\/ \\E n \\in Nodes : Timeout(n) \\/ Win(n)\n  \\/ \\E n, c \\in Nodes : Grant(n, c)\n\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\n\nAtMostOneLeader == Cardinality({n \\in Nodes : role[n] = \"leader\"}) <= 1\n\nElectsLeader == <>(\\E n \\in Nodes : role[n] = \"leader\")\n====",
    "cfg": "SPECIFICATION Spec\nINVARIANT AtMostOneLeader\nPROPERTY ElectsLeader\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "lease-lock",
    "name": "Lease-based lock",
    "group": "protocols",
    "note": "The service expires a lease the client still trusts, then grants it again: two holders at once.",
    "tla": "---- MODULE LeaseLock ----\n\\* A lock service hands out a lease. The service expires the lease on its own\n\\* clock; a paused client does not find out until its own timer fires.\nClients == {\"a\", \"b\"}\n\nVARIABLES holder, believes   \\* the service's view, and each client's own view\n\nInit ==\n  /\\ holder = \"none\"\n  /\\ believes = [c \\in Clients |-> FALSE]\n\nAcquire(c) ==\n  /\\ holder = \"none\" /\\ ~believes[c]\n  /\\ holder' = c\n  /\\ believes' = [believes EXCEPT ![c] = TRUE]\n\nRelease(c) ==\n  /\\ holder = c /\\ believes[c]\n  /\\ holder' = \"none\"\n  /\\ believes' = [believes EXCEPT ![c] = FALSE]\n\n\\* The lease runs out on the service. The client is not told.\nExpire ==\n  /\\ holder # \"none\"\n  /\\ holder' = \"none\"\n  /\\ UNCHANGED believes\n\n\\* The client's own timer fires and it stops using the lock.\nNotice(c) ==\n  /\\ believes[c] /\\ holder # c\n  /\\ believes' = [believes EXCEPT ![c] = FALSE]\n  /\\ UNCHANGED holder\n\nNext == Expire \\/ \\E c \\in Clients : Acquire(c) \\/ Release(c) \\/ Notice(c)\n\nOneHolder == ~(believes[\"a\"] /\\ believes[\"b\"])\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT OneHolder",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "tpc-buggy",
    "name": "Two-phase commit (premature commit bug)",
    "group": "protocols",
    "note": "Coordinator commits as soon as any single participant prepares, breaking atomicity.",
    "tla": "---- MODULE TwoPhaseBuggy ----\nCONSTANT Participants\nVARIABLES pState, cState, prepared, msgs\n\nInit ==\n  /\\ pState = [p \\in Participants |-> \"working\"]\n  /\\ cState = \"init\"\n  /\\ prepared = {}\n  /\\ msgs = {}\n\nPrepare(p) ==\n  /\\ pState[p] = \"working\"\n  /\\ pState' = [pState EXCEPT ![p] = \"prepared\"]\n  /\\ msgs' = msgs \\cup {[type |-> \"prepared\", from |-> p]}\n  /\\ UNCHANGED <<cState, prepared>>\n\nRefuse(p) ==\n  /\\ pState[p] = \"working\"\n  /\\ pState' = [pState EXCEPT ![p] = \"aborted\"]\n  /\\ UNCHANGED <<cState, prepared, msgs>>\n\nRecvPrepared(p) ==\n  /\\ cState = \"init\"\n  /\\ [type |-> \"prepared\", from |-> p] \\in msgs\n  /\\ prepared' = prepared \\cup {p}\n  /\\ UNCHANGED <<pState, cState, msgs>>\n\n\\* Bug: commits when prepared is non-empty instead of waiting for all participants.\nCommit ==\n  /\\ cState = \"init\"\n  /\\ prepared # {}\n  /\\ cState' = \"committed\"\n  /\\ msgs' = msgs \\cup {[type |-> \"commit\"]}\n  /\\ UNCHANGED <<pState, prepared>>\n\nRecvCommit(p) ==\n  /\\ [type |-> \"commit\"] \\in msgs\n  /\\ pState[p] = \"prepared\"\n  /\\ pState' = [pState EXCEPT ![p] = \"committed\"]\n  /\\ UNCHANGED <<cState, prepared, msgs>>\n\nNext ==\n  \\/ Commit\n  \\/ \\E p \\in Participants : Prepare(p) \\/ Refuse(p) \\/ RecvPrepared(p) \\/ RecvCommit(p)\n\nConsistent ==\n  \\A p, q \\in Participants : ~(pState[p] = \"committed\" /\\ pState[q] = \"aborted\")\n====",
    "cfg": "CONSTANT Participants = {p1, p2}\nINIT Init\nNEXT Next\nINVARIANT Consistent\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "paxos-voting",
    "name": "Single-decree Paxos (Voting)",
    "group": "protocols",
    "note": "Single-decree Paxos voting: intersecting quorums guarantee agreement on one value.",
    "tla": "---- MODULE PaxosVoting ----\nEXTENDS Integers, FiniteSets\nCONSTANTS Acceptors, Values, MaxBallot\nVARIABLES maxBal, votes\n\nBallots == 0..MaxBallot\nQuorums == {Q \\in SUBSET Acceptors : 2 * Cardinality(Q) > Cardinality(Acceptors)}\n\nInit ==\n  /\\ maxBal = [a \\in Acceptors |-> -1]\n  /\\ votes  = [a \\in Acceptors |-> {}]\n\nVotedFor(a, b, v) == <<b, v>> \\in votes[a]\n\nDidNotVoteIn(a, b) == \\A v \\in Values : ~VotedFor(a, b, v)\n\nSafeAt(b, v) ==\n  \\E Q \\in Quorums :\n    /\\ \\A a \\in Q : maxBal[a] >= b\n    /\\ \\/ \\A a \\in Q : \\A c \\in 0..(b - 1) : DidNotVoteIn(a, c)\n       \\/ \\E c \\in 0..(b - 1) :\n            /\\ \\E a \\in Q : VotedFor(a, c, v)\n            /\\ \\A a \\in Q : \\A d \\in (c + 1)..(b - 1) : DidNotVoteIn(a, d)\n\nIncreaseMaxBal(a, b) ==\n  /\\ b > maxBal[a]\n  /\\ maxBal' = [maxBal EXCEPT ![a] = b]\n  /\\ UNCHANGED votes\n\nVoteFor(a, b, v) ==\n  /\\ maxBal[a] <= b\n  /\\ \\A vt \\in votes[a] : vt[1] # b\n  /\\ \\A c \\in Acceptors : \\A w \\in Values : VotedFor(c, b, w) => w = v\n  /\\ SafeAt(b, v)\n  /\\ votes' = [votes EXCEPT ![a] = @ \\cup {<<b, v>>}]\n  /\\ maxBal' = [maxBal EXCEPT ![a] = b]\n\nNext ==\n  \\E a \\in Acceptors, b \\in Ballots :\n    IncreaseMaxBal(a, b) \\/ (\\E v \\in Values : VoteFor(a, b, v))\n\nChosen(v) == \\E b \\in Ballots, Q \\in Quorums : \\A a \\in Q : VotedFor(a, b, v)\nAgreement == \\A v1, v2 \\in Values : (Chosen(v1) /\\ Chosen(v2)) => v1 = v2\n====",
    "cfg": "CONSTANTS\n  Acceptors = {a1, a2, a3}\n  Values = {v1, v2}\n  MaxBallot = 1\nINIT Init\nNEXT Next\nINVARIANT Agreement\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "leader-election",
    "name": "Quorum leader election",
    "group": "protocols",
    "note": "Each server votes at most once per term, so at most one leader can be elected per term.",
    "tla": "---- MODULE LeaderElection ----\nEXTENDS Naturals, FiniteSets\nCONSTANTS Servers, MaxTerm\nVARIABLES term, votedFor, role, votesGranted\n\nTerms == 1..MaxTerm\nQuorums == {Q \\in SUBSET Servers : 2 * Cardinality(Q) > Cardinality(Servers)}\n\nInit ==\n  /\\ term = [s \\in Servers |-> 1]\n  /\\ votedFor = [s \\in Servers |-> \"none\"]\n  /\\ role = [s \\in Servers |-> \"follower\"]\n  /\\ votesGranted = [s \\in Servers |-> {}]\n\nStartElection(s) ==\n  /\\ role[s] = \"follower\"\n  /\\ term[s] < MaxTerm\n  /\\ term' = [term EXCEPT ![s] = @ + 1]\n  /\\ role' = [role EXCEPT ![s] = \"candidate\"]\n  /\\ votedFor' = [votedFor EXCEPT ![s] = s]\n  /\\ votesGranted' = [votesGranted EXCEPT ![s] = {s}]\n\nGrantVote(v, c) ==\n  /\\ role[c] = \"candidate\"\n  /\\ term[v] <= term[c]\n  /\\ (term[v] < term[c] \\/ votedFor[v] \\in {\"none\", c})\n  /\\ term' = [term EXCEPT ![v] = term[c]]\n  /\\ votedFor' = [votedFor EXCEPT ![v] = c]\n  /\\ role' = [role EXCEPT ![v] = IF term[v] < term[c] THEN \"follower\" ELSE @]\n  /\\ votesGranted' = [votesGranted EXCEPT ![c] = @ \\cup {v}]\n\nBecomeLeader(c) ==\n  /\\ role[c] = \"candidate\"\n  /\\ votesGranted[c] \\in Quorums\n  /\\ role' = [role EXCEPT ![c] = \"leader\"]\n  /\\ UNCHANGED <<term, votedFor, votesGranted>>\n\nNext ==\n  \\E s \\in Servers :\n    StartElection(s) \\/ BecomeLeader(s) \\/ (\\E c \\in Servers : GrantVote(s, c))\n\nOneLeaderPerTerm ==\n  \\A a, b \\in Servers :\n    (role[a] = \"leader\" /\\ role[b] = \"leader\" /\\ term[a] = term[b]) => a = b\n====",
    "cfg": "CONSTANTS\n  Servers = {s1, s2, s3}\n  MaxTerm = 2\nINIT Init\nNEXT Next\nINVARIANT OneLeaderPerTerm\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "starvation",
    "name": "Starvation",
    "group": "liveness",
    "note": "Process b takes the lock again and again while a waits. The loop is the counterexample.",
    "tla": "---- MODULE Starvation ----\n\\* Two processes share a lock. Whoever is waiting when it frees up may grab it,\n\\* so a fast process can keep winning while the other waits forever.\nProcs == {\"a\", \"b\"}\n\nVARIABLES pc, lock\n\nvars == <<pc, lock>>\n\nInit == pc = [p \\in Procs |-> \"idle\"] /\\ lock = \"free\"\n\nWant(p) == pc[p] = \"idle\" /\\ pc' = [pc EXCEPT ![p] = \"waiting\"] /\\ UNCHANGED lock\n\nEnter(p) ==\n  /\\ pc[p] = \"waiting\" /\\ lock = \"free\"\n  /\\ lock' = p /\\ pc' = [pc EXCEPT ![p] = \"critical\"]\n\nLeave(p) == pc[p] = \"critical\" /\\ lock' = \"free\" /\\ pc' = [pc EXCEPT ![p] = \"idle\"]\n\nNext == \\E p \\in Procs : Want(p) \\/ Enter(p) \\/ Leave(p)\n\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\n\nNoStarvation == \\A p \\in Procs : pc[p] = \"waiting\" ~> pc[p] = \"critical\"\n====",
    "cfg": "SPECIFICATION Spec\nPROPERTY NoStarvation",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "starvation-fixed",
    "name": "Fair lock (strong fairness)",
    "group": "liveness",
    "note": "Per-process strong fairness on Enter(p) guarantees every waiting process enters.",
    "tla": "---- MODULE FairLock ----\nProcs == {\"a\", \"b\"}\n\nVARIABLES pc, lock\nvars == <<pc, lock>>\n\nInit == pc = [p \\in Procs |-> \"idle\"] /\\ lock = \"free\"\n\nWant(p) == pc[p] = \"idle\" /\\ pc' = [pc EXCEPT ![p] = \"waiting\"] /\\ UNCHANGED lock\n\nEnter(p) ==\n  /\\ pc[p] = \"waiting\" /\\ lock = \"free\"\n  /\\ lock' = p /\\ pc' = [pc EXCEPT ![p] = \"critical\"]\n\nLeave(p) == pc[p] = \"critical\" /\\ lock' = \"free\" /\\ pc' = [pc EXCEPT ![p] = \"idle\"]\n\nNext == \\E p \\in Procs : Want(p) \\/ Enter(p) \\/ Leave(p)\n\nSpec ==\n  /\\ Init\n  /\\ [][Next]_vars\n  /\\ \\A p \\in Procs : SF_vars(Enter(p)) /\\ WF_vars(Leave(p))\n\nNoStarvation == \\A p \\in Procs : pc[p] = \"waiting\" ~> pc[p] = \"critical\"\n====",
    "cfg": "SPECIFICATION Spec\nPROPERTY NoStarvation",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "channel-delivery",
    "name": "Reliable channel delivery",
    "group": "liveness",
    "note": "Under weak fairness on Deliver and Ack, every sent message is eventually acknowledged.",
    "tla": "---- MODULE ChannelDelivery ----\nEXTENDS Naturals\nCONSTANT MaxId\nVARIABLES sent, inFlight, acked\n\nvars == <<sent, inFlight, acked>>\n\nInit == sent = 0 /\\ inFlight = {} /\\ acked = {}\n\nSend ==\n  /\\ sent < MaxId\n  /\\ sent' = sent + 1\n  /\\ inFlight' = inFlight \\cup {sent + 1}\n  /\\ UNCHANGED acked\n\nDeliver(m) ==\n  /\\ m \\in inFlight\n  /\\ inFlight' = inFlight \\ {m}\n  /\\ acked' = acked \\cup {m}\n  /\\ UNCHANGED sent\n\nNext == Send \\/ (\\E m \\in 1..MaxId : Deliver(m))\n\nSpec == Init /\\ [][Next]_vars /\\ \\A m \\in 1..MaxId : WF_vars(Deliver(m))\n\nEventuallyAcked == \\A m \\in 1..MaxId : (m \\in inFlight) ~> (m \\in acked)\n====",
    "cfg": "CONSTANT MaxId = 3\nSPECIFICATION Spec\nPROPERTY EventuallyAcked\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "alternating-bit",
    "name": "Alternating bit protocol",
    "group": "liveness",
    "note": "Frames and acks can be lost. Make Receive ignore the bit and a resent frame is delivered twice.",
    "tla": "---- MODULE AlternatingBit ----\nEXTENDS Naturals\nCONSTANT MaxMsg\nVARIABLES sendSeq, recvSeq, wire, ackWire\n\nvars == <<sendSeq, recvSeq, wire, ackWire>>\n\nEmptyWire == [has |-> FALSE, bit |-> 0, val |-> 0]\nEmptyAck  == [has |-> FALSE, bit |-> 0]\n\nInit == sendSeq = 0 /\\ recvSeq = 0 /\\ wire = EmptyWire /\\ ackWire = EmptyAck\n\nSend ==\n  /\\ sendSeq < MaxMsg\n  /\\ wire' = [has |-> TRUE, bit |-> sendSeq % 2, val |-> sendSeq]\n  /\\ UNCHANGED <<sendSeq, recvSeq, ackWire>>\n\nDropMsg ==\n  /\\ wire.has\n  /\\ wire' = EmptyWire\n  /\\ UNCHANGED <<sendSeq, recvSeq, ackWire>>\n\nRecv ==\n  /\\ wire.has\n  /\\ wire.bit = recvSeq % 2\n  /\\ recvSeq' = recvSeq + 1\n  /\\ ackWire' = [has |-> TRUE, bit |-> wire.bit]\n  /\\ wire' = EmptyWire\n  /\\ UNCHANGED sendSeq\n\nRecvDup ==\n  /\\ wire.has\n  /\\ wire.bit # recvSeq % 2\n  /\\ ackWire' = [has |-> TRUE, bit |-> wire.bit]\n  /\\ wire' = EmptyWire\n  /\\ UNCHANGED <<sendSeq, recvSeq>>\n\nRecvAck ==\n  /\\ ackWire.has\n  /\\ sendSeq' = IF ackWire.bit = sendSeq % 2 THEN sendSeq + 1 ELSE sendSeq\n  /\\ ackWire' = EmptyAck\n  /\\ UNCHANGED <<recvSeq, wire>>\n\nNext == Send \\/ DropMsg \\/ Recv \\/ RecvDup \\/ RecvAck\n\nSpec ==\n  /\\ Init\n  /\\ [][Next]_vars\n  /\\ WF_vars(Send)\n  /\\ SF_vars(Recv)\n  /\\ SF_vars(RecvDup)\n  /\\ WF_vars(RecvAck)\n\nInOrder == recvSeq \\in {sendSeq, sendSeq + 1}\nAllDelivered == <>(sendSeq = MaxMsg /\\ recvSeq = MaxMsg)\n====",
    "cfg": "CONSTANT MaxMsg = 3\nSPECIFICATION Spec\nINVARIANT InOrder\nPROPERTY AllDelivered\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "token-ring",
    "name": "Self-stabilizing token ring",
    "group": "liveness",
    "note": "One fault overwrites a counter. Every corrupted state drains back to a ring with a single token.",
    "tla": "---- MODULE TokenRing ----\nEXTENDS Naturals\n\\* Dijkstra's self-stabilizing token ring. Three nodes each hold a counter.\n\\* Node 1 holds a token when its counter equals the last node's; any other node\n\\* holds one when its counter differs from its left neighbour's.\nN == 3\nK == 3\n\nVARIABLES c, faulted\n\nvars == <<c, faulted>>\n\nInit == c = <<0, 0, 0>> /\\ faulted = FALSE\n\nHasToken(i) == IF i = 1 THEN c[1] = c[N] ELSE c[i] # c[i - 1]\n\nPass(i) ==\n  /\\ HasToken(i)\n  /\\ c' = [c EXCEPT ![i] = IF i = 1 THEN (c[1] + 1) % K ELSE c[i - 1]]\n  /\\ UNCHANGED faulted\n\n\\* One fault, at any time, overwrites one counter with a wrong value.\nFault(i, v) ==\n  /\\ ~faulted /\\ v # c[i]\n  /\\ c' = [c EXCEPT ![i] = v]\n  /\\ faulted' = TRUE\n\nNext == \\E i \\in 1..N : Pass(i) \\/ \\E v \\in 0..(K - 1) : Fault(i, v)\n\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\n\nOneToken == \\E i \\in 1..N : HasToken(i) /\\ \\A j \\in 1..N : HasToken(j) => j = i\n\n\\* After the fault the ring gets back to one token and keeps exactly one.\nStabilizes == <>[]OneToken\n====",
    "cfg": "SPECIFICATION Spec\nPROPERTY Stabilizes",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "pluscal-peterson",
    "name": "Peterson's mutex (PlusCal)",
    "group": "pluscal",
    "note": "Mutual exclusion holds. Swap labels a2 and a3 and both processes reach cs together.",
    "tla": "---- MODULE Peterson ----\nEXTENDS Naturals\n\n(* --algorithm Peterson {\n  variables flag = [i \\in {0, 1} |-> FALSE], turn = 0;\n  process (P \\in {0, 1})\n  {\n    a1: while (TRUE) {\n      a2: flag[self] := TRUE;\n      a3: turn := 1 - self;\n      a4: await (flag[1 - self] = FALSE) \\/ (turn = self);\n      cs: skip;\n      a5: flag[self] := FALSE;\n    }\n  }\n} *)\n\nMutualExclusion == ~(pc[0] = \"cs\" /\\ pc[1] = \"cs\")\n====",
    "cfg": "SPECIFICATION Spec\nINVARIANT MutualExclusion",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "pluscal-naive-lock",
    "name": "Naive flag lock (PlusCal bug)",
    "group": "pluscal",
    "note": "Checking the other flag before raising your own lets both processes enter cs.",
    "tla": "---- MODULE NaiveLock ----\nEXTENDS Naturals\n\n(* --algorithm NaiveLock {\n  variable flag = [i \\in {0, 1} |-> FALSE];\n  process (P \\in {0, 1})\n  {\n    loop: while (TRUE) {\n      check: await flag[1 - self] = FALSE;\n      raise: flag[self] := TRUE;\n      cs:    skip;\n      drop:  flag[self] := FALSE;\n    }\n  }\n} *)\n\nMutualExclusion == ~(pc[0] = \"cs\" /\\ pc[1] = \"cs\")\n====",
    "cfg": "SPECIFICATION Spec\nINVARIANT MutualExclusion",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "pluscal-euclid",
    "name": "Euclid's GCD (PlusCal P-syntax)",
    "group": "pluscal",
    "note": "P-syntax algorithm computing gcd(12, 8) and verifying the final value.",
    "tla": "---- MODULE EuclidGCD ----\nEXTENDS Naturals\n\n(* --algorithm EuclidGCD\nvariables x = 12, y = 8;\nbegin\n  Loop:\n    while x # y do\n      if x > y then\n        x := x - y;\n      else\n        y := y - x;\n      end if;\n    end while;\nend algorithm; *)\n\nCorrectResult == (pc = \"Done\") => (x = 4 /\\ y = 4)\n====",
    "cfg": "SPECIFICATION Spec\nINVARIANT CorrectResult\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "pluscal-bank",
    "name": "Concurrent ATM overdraft (PlusCal)",
    "group": "pluscal",
    "note": "Two ATMs check the balance and withdraw in separate steps, causing a negative balance.",
    "tla": "---- MODULE BankATM ----\nEXTENDS Integers\n\n(* --algorithm BankATM {\n  variable balance = 10;\n  process (ATM \\in {1, 2})\n  variable amt = 7;\n  {\n    check:\n      if (balance >= amt) {\n        deduct: balance := balance - amt;\n      }\n  }\n} *)\n\nNoOverdraft == balance >= 0\n====",
    "cfg": "SPECIFICATION Spec\nINVARIANT NoOverdraft\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "symbolic-bank",
    "name": "Bank transfers",
    "group": "proofs",
    "note": "A billion starting balances is too many to enumerate. Induction proves the total is conserved.",
    "tla": "---- MODULE SymbolicBank ----\nEXTENDS Integers\nVARIABLES alice, bob\n\nInit ==\n  /\\ alice \\in 1..1000000000\n  /\\ bob = 1000000000 - alice\n\nTransfer(amt) ==\n  /\\ amt <= alice\n  /\\ alice' = alice - amt\n  /\\ bob' = bob + amt\n\nNext ==\n  \\/ (\\E amt \\in 1..1000000000 : Transfer(amt))\n  \\/ UNCHANGED <<alice, bob>>\n\nTotalConserved ==\n  alice >= 0 /\\ bob >= 0 /\\ alice + bob = 1000000000\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT TotalConserved",
    "deadlock": false,
    "symbolic": true,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "symbolic-token-bucket",
    "name": "Token bucket rate limiter (Symbolic)",
    "group": "proofs",
    "note": "Symbolic checking proves the bucket stays within [0, 1000000] without enumerating states.",
    "tla": "---- MODULE TokenBucket ----\nEXTENDS Integers\nVARIABLE tokens\n\nCap == 1000000\n\nInit == tokens \\in 0..Cap\n\nRefill ==\n  \\E n \\in 1..1000 :\n    tokens' = IF tokens + n <= Cap THEN tokens + n ELSE Cap\n\nConsume ==\n  \\E cost \\in 1..500 :\n    /\\ tokens >= cost\n    /\\ tokens' = tokens - cost\n\nNext == Refill \\/ Consume \\/ UNCHANGED tokens\n\nInRange == tokens >= 0 /\\ tokens <= Cap\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT InRange",
    "deadlock": false,
    "symbolic": true,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "symbolic-overflow",
    "name": "Unsafe accumulator (symbolic)",
    "group": "proofs",
    "note": "Symbolic checking finds a counterexample across a million-value starting domain.",
    "tla": "---- MODULE UnsafeAccum ----\nEXTENDS Integers\nVARIABLE x\n\nInit == x = 0\n\nStep ==\n  /\\ x <= 800000\n  /\\ x' = x + 350000\n\nNext == Step \\/ UNCHANGED x\n\nWithinCap == x <= 1000000\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT WithinCap",
    "deadlock": false,
    "symbolic": true,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "auto-symmetry",
    "name": "Quorum votes",
    "group": "proofs",
    "note": "Eight interchangeable nodes: 6,561 states collapse to 45 once permutations count as one.",
    "tla": "---- MODULE SymVotes ----\nCONSTANT Nodes\nVARIABLE state\n\nInit == state = [n \\in Nodes |-> \"idle\"]\n\nVote(n, v) ==\n  /\\ state[n] = \"idle\"\n  /\\ state' = [state EXCEPT ![n] = v]\n\nNext ==\n  \\/ (\\E n \\in Nodes : Vote(n, \"yes\") \\/ Vote(n, \"no\"))\n  \\/ UNCHANGED state\n\nTypeOK == \\A n \\in Nodes : state[n] \\in {\"idle\", \"yes\", \"no\"}\n====",
    "cfg": "CONSTANT Nodes = {n1, n2, n3, n4, n5, n6, n7, n8}\nINIT Init\nNEXT Next\nINVARIANT TypeOK",
    "deadlock": false,
    "symbolic": false,
    "symmetry": true,
    "fixture": null,
    "tlc": {
      "status": "ok",
      "distinct": 6561
    }
  },
  {
    "id": "auto-symmetry-locks",
    "name": "Distributed lock server (symmetry)",
    "group": "proofs",
    "note": "Five interchangeable clients contend for one lock; 112 states reduce to 11 classes.",
    "tla": "---- MODULE SymLockServer ----\nCONSTANT Clients\nVARIABLES clientState, lockHolder\n\nInit ==\n  /\\ clientState = [c \\in Clients |-> \"idle\"]\n  /\\ lockHolder = \"none\"\n\nRequest(c) ==\n  /\\ clientState[c] = \"idle\"\n  /\\ clientState' = [clientState EXCEPT ![c] = \"waiting\"]\n  /\\ UNCHANGED lockHolder\n\nGrant(c) ==\n  /\\ clientState[c] = \"waiting\"\n  /\\ lockHolder = \"none\"\n  /\\ lockHolder' = c\n  /\\ clientState' = [clientState EXCEPT ![c] = \"holding\"]\n\nRelease(c) ==\n  /\\ clientState[c] = \"holding\"\n  /\\ lockHolder = c\n  /\\ lockHolder' = \"none\"\n  /\\ clientState' = [clientState EXCEPT ![c] = \"idle\"]\n\nNext == \\E c \\in Clients : Request(c) \\/ Grant(c) \\/ Release(c)\n\nMutualExclusion ==\n  \\A a, b \\in Clients : (clientState[a] = \"holding\" /\\ clientState[b] = \"holding\") => a = b\n====",
    "cfg": "CONSTANT Clients = {c1, c2, c3, c4, c5}\nINIT Init\nNEXT Next\nINVARIANT MutualExclusion",
    "deadlock": false,
    "symbolic": false,
    "symmetry": true,
    "fixture": null,
    "tlc": {
      "status": "ok",
      "distinct": 112
    }
  },
  {
    "id": "ewd998",
    "name": "EWD998 termination detection",
    "group": "real-world",
    "note": "Dijkstra's token-ring termination detection algorithm.",
    "tla": "---- MODULE EWD998Small ----\nEXTENDS Integers\nCONSTANT N\n\nNode == 0..(N - 1)\nColor == {\"white\", \"black\"}\n\nVARIABLES active, color, counter, pending, token\n\nInit ==\n  /\\ active \\in [Node -> BOOLEAN]\n  /\\ color = [i \\in Node |-> \"white\"]\n  /\\ counter = [i \\in Node |-> 0]\n  /\\ pending = [i \\in Node |-> 0]\n  /\\ token = [pos |-> 0, q |-> 0, color |-> \"black\"]\n\nInitiateProbe ==\n  /\\ token.pos = 0\n  /\\ (token.color = \"black\" \\/ color[0] = \"black\" \\/ counter[0] + token.q > 0)\n  /\\ token' = [pos |-> N - 1, q |-> 0, color |-> \"white\"]\n  /\\ color' = [color EXCEPT ![0] = \"white\"]\n  /\\ UNCHANGED <<active, counter, pending>>\n\nPassToken(i) ==\n  /\\ ~active[i]\n  /\\ token.pos = i\n  /\\ token' = [pos |-> i - 1, q |-> token.q + counter[i],\n               color |-> IF color[i] = \"black\" THEN \"black\" ELSE token.color]\n  /\\ color' = [color EXCEPT ![i] = \"white\"]\n  /\\ UNCHANGED <<active, counter, pending>>\n\nSendMsg(i) ==\n  /\\ active[i]\n  /\\ counter[i] < 1\n  /\\ counter' = [counter EXCEPT ![i] = @ + 1]\n  /\\ \\E j \\in Node \\ {i} : pending' = [pending EXCEPT ![j] = @ + 1]\n  /\\ UNCHANGED <<active, color, token>>\n\nRecvMsg(i) ==\n  /\\ pending[i] > 0\n  /\\ pending' = [pending EXCEPT ![i] = @ - 1]\n  /\\ counter' = [counter EXCEPT ![i] = @ - 1]\n  /\\ color' = [color EXCEPT ![i] = \"black\"]\n  /\\ active' = [active EXCEPT ![i] = TRUE]\n  /\\ UNCHANGED token\n\nDeactivate(i) ==\n  /\\ active[i]\n  /\\ active' = [active EXCEPT ![i] = FALSE]\n  /\\ UNCHANGED <<color, counter, pending, token>>\n\nNext ==\n  \\/ InitiateProbe\n  \\/ \\E i \\in Node \\ {0} : PassToken(i)\n  \\/ \\E i \\in Node : SendMsg(i) \\/ RecvMsg(i) \\/ Deactivate(i)\n\nTerminationDetected ==\n  token.pos = 0 /\\ token.color = \"white\" /\\ token.q + counter[0] = 0 /\\ color[0] = \"white\" /\\ ~active[0]\n\nTerminated == \\A i \\in Node : ~active[i] /\\ pending[i] = 0\n\nSafety == TerminationDetected => Terminated\n====",
    "cfg": "CONSTANT N = 2\nINIT Init\nNEXT Next\nINVARIANT Safety\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "lamport-mutex",
    "name": "Lamport's logical-clock mutex",
    "group": "real-world",
    "note": "Lamport's 1978 logical-clock distributed mutual exclusion algorithm.",
    "tla": "---- MODULE LamportMutexSmall ----\nEXTENDS Naturals, Sequences\nCONSTANTS N, MaxClock\n\nProc == 1..N\n\nVARIABLES clock, req, ack, network, crit\n\nInit ==\n  /\\ clock = [p \\in Proc |-> 1]\n  /\\ req = [p \\in Proc |-> [q \\in Proc |-> 0]]\n  /\\ ack = [p \\in Proc |-> {}]\n  /\\ network = [p \\in Proc |-> [q \\in Proc |-> <<>>]]\n  /\\ crit = {}\n\nBeats(p, q) ==\n  req[p][q] = 0 \\/ req[p][p] < req[p][q] \\/ (req[p][p] = req[p][q] /\\ p < q)\n\nBroadcast(s, m) ==\n  [r \\in Proc |-> IF s = r THEN network[s][r] ELSE Append(network[s][r], m)]\n\nRequest(p) ==\n  /\\ req[p][p] = 0\n  /\\ clock[p] <= MaxClock\n  /\\ req' = [req EXCEPT ![p][p] = clock[p]]\n  /\\ network' = [network EXCEPT ![p] = Broadcast(p, [type |-> \"req\", clock |-> clock[p]])]\n  /\\ ack' = [ack EXCEPT ![p] = {p}]\n  /\\ UNCHANGED <<clock, crit>>\n\nReceiveRequest(p, q) ==\n  /\\ network[q][p] # <<>>\n  /\\ LET m == Head(network[q][p])\n     IN /\\ m.type = \"req\"\n        /\\ req' = [req EXCEPT ![p][q] = m.clock]\n        /\\ clock' = [clock EXCEPT ![p] = IF m.clock > clock[p] THEN m.clock + 1 ELSE @ + 1]\n        /\\ network' = [network EXCEPT ![q][p] = Tail(@),\n                                      ![p][q] = Append(@, [type |-> \"ack\", clock |-> 0])]\n        /\\ UNCHANGED <<ack, crit>>\n\nReceiveAck(p, q) ==\n  /\\ network[q][p] # <<>>\n  /\\ Head(network[q][p]).type = \"ack\"\n  /\\ ack' = [ack EXCEPT ![p] = @ \\cup {q}]\n  /\\ network' = [network EXCEPT ![q][p] = Tail(@)]\n  /\\ UNCHANGED <<clock, req, crit>>\n\nEnter(p) ==\n  /\\ p \\notin crit\n  /\\ ack[p] = Proc\n  /\\ \\A q \\in Proc \\ {p} : Beats(p, q)\n  /\\ crit' = crit \\cup {p}\n  /\\ UNCHANGED <<clock, req, ack, network>>\n\nExit(p) ==\n  /\\ p \\in crit\n  /\\ crit' = crit \\ {p}\n  /\\ network' = [network EXCEPT ![p] = Broadcast(p, [type |-> \"rel\", clock |-> 0])]\n  /\\ req' = [req EXCEPT ![p][p] = 0]\n  /\\ ack' = [ack EXCEPT ![p] = {}]\n  /\\ UNCHANGED clock\n\nReceiveRelease(p, q) ==\n  /\\ network[q][p] # <<>>\n  /\\ Head(network[q][p]).type = \"rel\"\n  /\\ req' = [req EXCEPT ![p][q] = 0]\n  /\\ network' = [network EXCEPT ![q][p] = Tail(@)]\n  /\\ UNCHANGED <<clock, ack, crit>>\n\nNext ==\n  \\E p \\in Proc :\n    \\/ Request(p) \\/ Enter(p) \\/ Exit(p)\n    \\/ \\E q \\in Proc \\ {p} : ReceiveRequest(p, q) \\/ ReceiveAck(p, q) \\/ ReceiveRelease(p, q)\n\nClockConstraint == \\A p \\in Proc : clock[p] <= MaxClock\n\nMutualExclusion == \\A p, q \\in crit : p = q\n====",
    "cfg": "CONSTANTS\n  N = 2\n  MaxClock = 2\nINIT Init\nNEXT Next\nCONSTRAINT ClockConstraint\nINVARIANT MutualExclusion\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "span-tree",
    "name": "Distributed spanning tree",
    "group": "real-world",
    "note": "Nodes exchange distances and converge on a rooted spanning tree.",
    "tla": "---- MODULE SpanTreeSmall ----\nEXTENDS Integers, FiniteSets\nCONSTANTS Nodes, Edges, Root, MaxDist\n\nNbrs(n) == {m \\in Nodes : {m, n} \\in Edges}\n\nVARIABLES mom, dist\nvars == <<mom, dist>>\n\nInit ==\n  /\\ mom = [n \\in Nodes |-> n]\n  /\\ dist = [n \\in Nodes |-> IF n = Root THEN 0 ELSE MaxDist]\n\nRelax(n, m) ==\n  /\\ m \\in Nbrs(n)\n  /\\ dist[m] + 1 < dist[n]\n  /\\ dist' = [dist EXCEPT ![n] = dist[m] + 1]\n  /\\ mom'  = [mom  EXCEPT ![n] = m]\n\nNext == \\E n, m \\in Nodes : Relax(n, m)\n\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\n\nTypeOK == mom \\in [Nodes -> Nodes] /\\ dist \\in [Nodes -> 0..MaxDist]\n\nTreeConverged ==\n  \\A n \\in Nodes :\n    n = Root \\/ (mom[n] \\in Nbrs(n) /\\ dist[n] = dist[mom[n]] + 1)\n\nEventuallyConverged == <>TreeConverged\n====",
    "cfg": "CONSTANTS\n  Nodes = {a, b, c, d}\n  Edges = {{a, b}, {b, c}, {c, d}, {a, d}}\n  Root = a\n  MaxDist = 4\nSPECIFICATION Spec\nINVARIANT TypeOK\nPROPERTY EventuallyConverged\nCHECK_DEADLOCK FALSE",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  },
  {
    "id": "barrier-sync",
    "name": "Reusable thread barrier",
    "group": "real-world",
    "note": "No thread leaves the barrier until every thread has arrived.",
    "tla": "---- MODULE BarrierSync ----\nEXTENDS Integers\nCONSTANT N\nVARIABLE pc\n\nvars == <<pc>>\nProcSet == 1..N\n\nInit == pc = [p \\in ProcSet |-> \"arriving\"]\n\nArrive(p) ==\n  /\\ pc[p] = \"arriving\"\n  /\\ pc' = [pc EXCEPT ![p] = \"waiting\"]\n\nReleaseAll ==\n  /\\ \\A p \\in ProcSet : pc[p] = \"waiting\"\n  /\\ pc' = [p \\in ProcSet |-> \"arriving\"]\n\nNext == (\\E p \\in ProcSet : Arrive(p)) \\/ ReleaseAll\n\nSpec == Init /\\ [][Next]_vars\n\nTypeOK == pc \\in [ProcSet -> {\"arriving\", \"waiting\"}]\n\nNoEarlyRelease ==\n  [][\\A p, q \\in ProcSet : (pc[p] = \"arriving\" /\\ pc[q] = \"waiting\") => pc'[q] = \"waiting\"]_vars\n====",
    "cfg": "CONSTANT N = 3\nSPECIFICATION Spec\nINVARIANT TypeOK\nPROPERTY NoEarlyRelease",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "fixture": null
  }
];

export function findPreset(id) {
  return PRESETS.find((p) => p.id === id) ?? null;
}
