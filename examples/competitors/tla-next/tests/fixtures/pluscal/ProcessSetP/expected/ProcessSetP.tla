---- MODULE ProcessSetP ----
EXTENDS Naturals, Sequences, TLC
CONSTANT N

(*
--algorithm ProcessSetP
variables turn = 1, count = 0;
process Worker \in 1..N
variables local = 0, pick \in {1, 2};
begin
  w1: await turn = self;
      local := count;
  w2: count := local + pick;
      turn := (self % N) + 1;
end process
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "12f34048" /\ chksum(tla) = "5e395c28")
VARIABLES pc, turn, count, local, pick

vars == << pc, turn, count, local, pick >>

ProcSet == (1..N)

Init == (* Global variables *)
        /\ turn = 1
        /\ count = 0
        (* Process Worker *)
        /\ local = [self \in 1..N |-> 0]
        /\ pick \in [1..N -> {1, 2}]
        /\ pc = [self \in ProcSet |-> "w1"]

w1(self) == /\ pc[self] = "w1"
            /\ turn = self
            /\ local' = [local EXCEPT ![self] = count]
            /\ pc' = [pc EXCEPT ![self] = "w2"]
            /\ UNCHANGED << turn, count, pick >>

w2(self) == /\ pc[self] = "w2"
            /\ count' = local[self] + pick[self]
            /\ turn' = (self % N) + 1
            /\ pc' = [pc EXCEPT ![self] = "Done"]
            /\ UNCHANGED << local, pick >>

Worker(self) == w1(self) \/ w2(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in 1..N: Worker(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
