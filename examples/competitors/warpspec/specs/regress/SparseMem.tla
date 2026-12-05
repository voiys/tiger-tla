---- MODULE SparseMem ----
\* Membership in sparse sets of values built at runtime: a bitset and a set literal in a
\* sparse set of sets, a record and a variant record in a sparse set of variant records,
\* records with a set field; a constant member decoded from its key; and functions over
\* runtime domains compared with constant functions and with a sequence; an empty
\* filter of one sparse set stored into another over a different universe; and a filter
\* of a sparse set with fewer possible members than slots
EXTENDS Naturals, Sequences, FiniteSets
VARIABLES ss, cur, msgs, tags, dom, q, near, far, step
Msg == [a : 1..3000] \cup [b : 1..3000]
TypeOK == /\ ss \subseteq SUBSET (1..13) /\ Cardinality(ss) <= 3
          /\ cur \subseteq 1..13
          /\ msgs \subseteq Msg /\ Cardinality(msgs) <= 3
          /\ tags \subseteq [v : SUBSET (1..13)] /\ Cardinality(tags) <= 2
          /\ dom \subseteq 1..3
          /\ q \in Seq(1..3) /\ Len(q) <= 3
          /\ near \subseteq 1..5000 /\ Cardinality(near) <= 2
          /\ far \subseteq 10000..14999 /\ Cardinality(far) <= 2
          /\ step \in 0..4
vars == <<ss, cur, msgs, tags, dom, q, near, far>>
Init == /\ ss = {{1}} /\ cur = {2} /\ msgs = {[a |-> 1]} /\ tags = {} /\ dom = {1}
        /\ q = <<1>> /\ near = {1} /\ far = {12345} /\ step = 0
Keep == /\ Cardinality(ss) < 3
        /\ ss' = ss \cup {cur}
        /\ cur' = IF 13 \in cur THEN {1} ELSE {x + 1 : x \in cur}
        /\ UNCHANGED <<near, far, msgs, tags, dom, q>>
Pair(i) == /\ Cardinality(ss) < 3
           /\ ss' = ss \cup {{i, i + 1}}
           /\ UNCHANGED <<near, far, cur, msgs, tags, dom, q>>
Send(i) == /\ Cardinality(msgs) < 3
           /\ msgs' = msgs \cup {IF i % 2 = 0 THEN [a |-> i] ELSE [b |-> i]}
           /\ UNCHANGED <<near, far, ss, cur, tags, dom, q>>
Tag == /\ Cardinality(tags) < 2
       /\ tags' = tags \cup {[v |-> cur]}
       /\ UNCHANGED <<near, far, ss, cur, msgs, dom, q>>
Grow == /\ dom' = IF 3 \in dom THEN {1} ELSE dom \cup {Cardinality(dom) + 1}
        /\ UNCHANGED <<near, far, ss, cur, msgs, tags, q>>
Push == /\ q' = IF Len(q) = 3 THEN <<>> ELSE Append(q, Len(q) + 1)
        /\ UNCHANGED <<near, far, ss, cur, msgs, tags, dom>>
Cast == /\ near' = {x \in far : FALSE}
        /\ UNCHANGED <<ss, cur, msgs, tags, dom, q, far>>
Reset == /\ ss # {} /\ msgs # {}
         /\ ss' = ss \ {CHOOSE x \in ss : TRUE}
         /\ msgs' = msgs \ {CHOOSE m \in msgs : TRUE}
         /\ UNCHANGED <<near, far, cur, tags, dom, q>>
Next == /\ step < 4 /\ step' = step + 1
        /\ \/ Keep \/ Reset \/ Cast \/ Tag \/ Grow \/ Push
           \/ \E i \in {1, 2, 3, 4} : Pair(i) \/ Send(i)
Inv == /\ \A x \in ss : x \in ss
       /\ \A m \in msgs : m \in msgs
       /\ \A t \in tags : t \in tags /\ t.v \in SUBSET (1..13)
       /\ (cur \in ss) = (\E x \in ss : x = cur)
       /\ ({1, 2} \in ss) = (\E x \in ss : x = {1, 2})
       /\ \A i \in 1..4 : ([a |-> i] \in msgs) = (\E m \in msgs : m = [a |-> i])
       /\ \A i \in 1..4 : ([b |-> i] \in msgs) = (\E m \in msgs : m = [b |-> i])
       /\ ([v |-> cur] \in tags) = (\E t \in tags : t.v = cur)
       /\ (CHOOSE m \in ({y \in msgs : FALSE} \cup {[b |-> 7]}) : TRUE) = [b |-> 7]
       /\ ([x \in dom |-> x] = [x \in {1} |-> x]) = (dom = {1})
       /\ ([x \in dom |-> 0] = <<0, 0>>) = (dom = {1, 2})
       /\ ([x \in dom |-> x] = q) = (dom = DOMAIN q)
       /\ Cardinality({x \in (({y \in near : FALSE} \cup {1}) \cup {1}) : TRUE}) = 1
====
