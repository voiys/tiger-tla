---- MODULE InitScopes ----
EXTENDS Naturals, TLC
(* --algorithm InitScopes {
   process (Worker \in {1,
          2})
     variables a = {self}, b \in a, c = b;
   { w: skip }
   process (One = 0)
     variables z = 1 = 1, t \in {TRUE, FALSE};
   { o: skip }
} *)
\* BEGIN TRANSLATION (chksum(pcal) = "f47029ef" /\ chksum(tla) = "52ede1dd")
VARIABLES pc, a, b, c, z, t

vars == << pc, a, b, c, z, t >>

ProcSet == (             {1,
            2}) \cup {0}

Init == (* Process Worker *)
        /\ a = [self \in              {1,
                         2} |-> {self}]
        /\ b \in [             {1,
                  2} -> a[CHOOSE self \in               {1,
                         2} : TRUE]]
        /\ c = [self \in              {1,
                         2} |-> b[self]]
        (* Process One *)
        /\ z = 1 = 1
        /\ t \in {TRUE, FALSE}
        /\ pc = [self \in ProcSet |-> CASE self \in              {1,
                                                    2} -> "w"
                                        [] self = 0 -> "o"]

w(self) == /\ pc[self] = "w"
           /\ TRUE
           /\ pc' = [pc EXCEPT ![self] = "Done"]
           /\ UNCHANGED << a, b, c, z, t >>

Worker(self) == w(self)

o == /\ pc[0] = "o"
     /\ TRUE
     /\ pc' = [pc EXCEPT ![0] = "Done"]
     /\ UNCHANGED << a, b, c, z, t >>

One == o

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == One
           \/ (\E self \in              {1,
                           2}: Worker(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
====
