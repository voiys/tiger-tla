---- MODULE LocalAssignment ----
EXTENDS Naturals, TLC
(* --algorithm LocalAssignment {
  variables result = 0;
  process (Workers \in 1..2)
    variables r = [first |-> 0, second |-> 0], n = 0;
  {
    update: r.first := self || r.second := n;
            n := r.first + r.second;
            result := n;
    check: assert n = r.first + r.second
  }
} *)
\* BEGIN TRANSLATION (chksum(pcal) = "342488e8" /\ chksum(tla) = "87dc8ca")
VARIABLES pc, result, r, n

vars == << pc, result, r, n >>

ProcSet == (1..2)

Init == (* Global variables *)
        /\ result = 0
        (* Process Workers *)
        /\ r = [self \in 1..2 |-> [first |-> 0, second |-> 0]]
        /\ n = [self \in 1..2 |-> 0]
        /\ pc = [self \in ProcSet |-> "update"]

update(self) == /\ pc[self] = "update"
                /\ r' = [r EXCEPT ![self].first = self,
                                  ![self].second = n[self]]
                /\ n' = [n EXCEPT ![self] = r'[self].first + r'[self].second]
                /\ result' = n'[self]
                /\ pc' = [pc EXCEPT ![self] = "check"]

check(self) == /\ pc[self] = "check"
               /\ Assert(n[self] = r[self].first + r[self].second, 
                         "Failure of assertion at line 11, column 12.")
               /\ pc' = [pc EXCEPT ![self] = "Done"]
               /\ UNCHANGED << result, r, n >>

Workers(self) == update(self) \/ check(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in 1..2: Workers(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
====
