---- MODULE Levels ----
(* Temporal properties that read TLCGet("level"). TLC takes the level from the state it has at hand
   when it evaluates a predicate: the level the search found a state at when it expands it, one more
   than the level of the state a step comes from for the state the step leads to (which is how the
   tableau sees a state), 1 in the state ENABLED makes up and in the guard of an IF over temporal
   formulas. So a state has several levels, and the properties below are checked on the graph TLC
   builds, not on the behaviours (docs/TLC_NOTES.md 7.6). y is outside the VIEW V and no property
   reads it. Used by test/liveness.test.ts, with the verdicts of Java TLC. *)
EXTENDS Naturals, TLC
VARIABLES x, y
vars == <<x, y>>
L == TLCGet("level")
G == 0 :> {1, 2, 4} @@ 1 :> {1, 3, 4} @@ 2 :> {3, 4} @@ 3 :> {0, 4} @@ 4 :> {1, 4}
Init == x \in {1, 3} /\ y = 0
Next == x' \in G[x] /\ y' = (y + x) % 2
Spec == Init /\ [][Next]_vars
SpecW == Spec /\ WF_vars(Next)
SpecS == Spec /\ SF_vars(L % 2 = 0 /\ Next) /\ WF_vars(Next)
V == x
P1 == <>(L = 5)
P2 == <>(L = 2)
P3 == []<>(L = 6)
P4 == []<>(L = 2)
P5 == <>[](L # 5)
P6 == (L = 4) ~> (L = 5)
P7 == (L = 2) ~> (L = 6)
P8 == (x = 1) ~> (L > 4)
P9 == [](L = 5 => <>(L = 4))
P10 == []((L > 2) => [](x # 4))
P11 == [](x = 0 => [](L < 3))
P12 == [](L <= 2 => [](L <= 5))
P13 == [](x = 4 => [](L # 4))
P14 == [](x = 3 => [](L # 2))
P15 == []<><<L' > 2>>_vars
P16 == []<><<L' > 3>>_vars
P17 == <>[][L' = L + 1 /\ L # 2]_vars
P18 == []<>(ENABLED <<L = 5 /\ Next>>_vars)
P19 == []<>(ENABLED <<L = 2 /\ Next>>_vars)
P20 == <>[](ENABLED <<L' # 6 /\ Next>>_vars)
P21 == <>[](ENABLED <<L' # 3 /\ Next>>_vars)
P22 == []<>(ENABLED <<L' = 1 /\ Next>>_vars)
P23 == [](x = 3 => <>(x = 1 /\ L = 5))
P24 == <>[](L > 3) => []<>(L = 3)
P25 == [](L = 4 => [](L # 6 => [](x # 4)))
P26 == <>(L = 6 /\ <>(L = 2))
P27 == [](L = 6 \/ <>(L >= 2))
P28 == (L = 5) ~> [](L # 5)
P29 == (L = 2) ~> [](L # 5)
P30 == []<>(L = 3) \/ <>[](x = 4)
P31 == []<>(L = 1) \/ <>[](x = 3)
P32 == IF L = 1 THEN <>(x = 9) ELSE []TRUE
P33 == IF L = 0 THEN <>(x = 9) ELSE []TRUE
P34 == (L = 2) => <>(x = 9)
P35 == []<><<TRUE>>_L
P36 == [](L <= 3)
====
