---- MODULE Flips ----
(* Three variables of which a VIEW hides one: V hides f and W hides y, and the fairness conditions and
   the properties speak of all three. The Q properties have the shape of safety properties, which are
   checked while the states are found (see Turns.tla for what TLC does under a VIEW). Used by
   test/liveness.test.ts. *)
EXTENDS Naturals
VARIABLES x, y, f
vars == <<x, y, f>>
Init == x = 0 /\ y = 0 /\ f = [i \in {1,2} |-> 0]
Inc == x < 2 /\ x' = x + 1 /\ UNCHANGED <<y, f>>
Same == x' = x /\ y' = y /\ UNCHANGED f
Flip == y' = 1 - y /\ UNCHANGED <<x, f>>
Reset == x = 2 /\ x' = 0 /\ UNCHANGED <<y, f>>
Alt == x < 2 /\ x' = x + 1 /\ y' = y /\ f' = f
Bump(i) == f[i] < 1 /\ f' = [f EXCEPT ![i] = 1] /\ UNCHANGED <<x, y>>
Clear == \E i \in DOMAIN f : f[i] = 1 /\ f' = [f EXCEPT ![i] = 0] /\ UNCHANGED <<x,y>>
Both == x' = (x + 1) % 3 /\ y' = 1 - y /\ UNCHANGED f
Next == Inc \/ Same \/ Flip \/ Reset \/ Alt \/ (\E i \in {1,2} : Bump(i)) \/ Clear \/ Both
Base == Init /\ [][Next]_vars
S4 == Base /\ WF_y(Flip) /\ SF_x(Inc \/ Reset)
P7 == [](x = 0 => <>(y = 1))
V == <<x, y>>
W == <<x, f>>
NoLimit == TRUE
Q2 == [](y = 1 => [](f[1] = 0))
Q3 == [](f[1] = 1 => [](y = 0))
Q4 == [](x = 1 => [](y = 0 \/ f[2] = 0))
Q5 == [](f[2] = 1 => [](x < 2))
Q6 == [](y = 1 /\ x = 2 => [](f[1] = 0 \/ x > 0))
====
