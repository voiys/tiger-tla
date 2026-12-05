---------------------------- MODULE TraceRich ----------------------------
\* a state over several words of records, sequences, functions, sets, tuples, strings and
\* model values; Safe fails once the queue is full and two messages were sent
EXTENDS Naturals, Sequences, FiniteSets
CONSTANTS Procs, MaxLen
VARIABLES pc, queue, msgs, info, seen, pair, trail, hist
States == {"idle", "wait", "done"}
TypeOK == /\ pc \in [Procs -> States]
          /\ queue \in Seq(Procs) /\ Len(queue) <= MaxLen
          /\ msgs \subseteq [from : Procs, val : 0..3]
          /\ info \in [count : 0..7, last : Procs, ok : BOOLEAN]
          /\ seen \in [1..2 -> BOOLEAN]
          /\ pair \in (0..3) \X {"x", "y"}
          /\ trail \in Seq([who : Procs, n : 0..3]) /\ Len(trail) <= MaxLen
          /\ hist \in [Procs -> SUBSET (0..7)]
Init == /\ pc = [p \in Procs |-> "idle"]
        /\ queue = <<>>
        /\ msgs = {}
        /\ info = [count |-> 0, last |-> CHOOSE p \in Procs : TRUE, ok |-> FALSE]
        /\ seen = <<FALSE, FALSE>>
        /\ pair = <<0, "x">>
        /\ trail = <<>>
        /\ hist = [p \in Procs |-> {}]
Enqueue(p) == /\ pc[p] = "idle"
              /\ Len(queue) < MaxLen
              /\ pc' = [pc EXCEPT ![p] = "wait"]
              /\ queue' = Append(queue, p)
              /\ seen' = [seen EXCEPT ![1] = TRUE]
              /\ UNCHANGED <<msgs, info, pair, trail, hist>>
Send(p, v) == /\ pc[p] = "wait"
              /\ v < 2
              /\ pc' = [pc EXCEPT ![p] = "done"]
              /\ msgs' = msgs \cup {[from |-> p, val |-> v + info.count]}
              /\ info' = [info EXCEPT !.count = @ + 1, !.last = p, !.ok = TRUE]
              /\ seen' = [seen EXCEPT ![2] = ~seen[2]]
              /\ pair' = <<v, IF v = 0 THEN "x" ELSE "y">>
              /\ trail' = Append(trail, [who |-> p, n |-> v])
              /\ hist' = [hist EXCEPT ![p] = @ \cup {info.count, 7}]
              /\ UNCHANGED queue
Next == \/ \E p \in Procs : Enqueue(p)
        \/ \E p \in Procs, v \in 0..1 : Send(p, v)
Safe == ~(Len(queue) = MaxLen /\ Cardinality(msgs) >= 2)
=============================================================================
