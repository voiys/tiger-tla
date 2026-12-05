---- MODULE Lasso ----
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
S1 == Base /\ WF_vars(Inc)
S2 == Base /\ WF_vars(Alt)
S3 == Base /\ WF_x(Flip)
S4 == Base /\ WF_y(Flip) /\ SF_x(Inc \/ Reset)
S5 == Base /\ WF_vars(\E i \in {1,2}: Bump(i))
S6 == Base /\ \A i \in {1,2}: WF_vars(Bump(i))
S7 == Base /\ WF_vars(Bump(1)) /\ SF_<<x>>(Inc) /\ SF_x(Reset)
S8 == Base /\ WF_vars(Clear) /\ WF_vars(Inc \/ Reset)
S9 == Base /\ WF_<<x, y>>(Next)
S10 == Base /\ WF_vars(Same) /\ WF_vars(Reset)
S11 == Base /\ SF_f(Clear) /\ WF_<<y>>(Flip) /\ WF_<<<<x>>, y>>(Inc)
S12 == Base /\ WF_x(Both) /\ SF_y(Both) /\ WF_f(Both)
S13 == Base /\ WF_vars(Inc /\ y = 0) /\ WF_vars(Reset)
S14 == Base /\ SF_x(Inc) /\ SF_x(Alt) /\ SF_y(Reset) /\ SF_x(Reset) /\ WF_f(Bump(2))
P1 == []<>(x = 2)
P2 == <>[](y = 1)
P3 == (x = 1) ~> (x = 0)
P4 == []<>(f[1] = 1)
P5 == <>(f[1] = 1 /\ f[2] = 1)
P6 == []<><<Inc>>_vars
P7 == [](x = 0 => <>(y = 1))
P8 == <>[](x = 2) \/ []<>(x = 0 /\ y = 1)
P9 == []<>(x = 2) /\ []<>(f[2] = 1)
V == <<x, y>>
W == <<x, f>>
NoLimit == TRUE
====
