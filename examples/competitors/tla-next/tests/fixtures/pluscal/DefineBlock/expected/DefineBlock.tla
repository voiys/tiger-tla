---- MODULE DefineBlock ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm DefineBlock {
  variables x = 0, y = 0;
  define {
    Sum == x + y
    Small(v) == v < 3
  }
  process (P \in 1..2)
    variable mine = 0;
  {
    d1: while (Small(Sum)) { x := x + 1; mine := Sum };
    d2: y := mine
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "6ec33654" /\ chksum(tla) = "1baed253")
VARIABLES pc, x, y

(* define statement *)
Sum == x + y
Small(v) == v < 3

VARIABLE mine

vars == << pc, x, y, mine >>

ProcSet == (1..2)

Init == (* Global variables *)
        /\ x = 0
        /\ y = 0
        (* Process P *)
        /\ mine = [self \in 1..2 |-> 0]
        /\ pc = [self \in ProcSet |-> "d1"]

d1(self) == /\ pc[self] = "d1"
            /\ IF Small(Sum)
                  THEN /\ x' = x + 1
                       /\ mine' = [mine EXCEPT ![self] = Sum]
                       /\ pc' = [pc EXCEPT ![self] = "d1"]
                  ELSE /\ pc' = [pc EXCEPT ![self] = "d2"]
                       /\ UNCHANGED << x, mine >>
            /\ y' = y

d2(self) == /\ pc[self] = "d2"
            /\ y' = mine[self]
            /\ pc' = [pc EXCEPT ![self] = "Done"]
            /\ UNCHANGED << x, mine >>

P(self) == d1(self) \/ d2(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in 1..2: P(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
