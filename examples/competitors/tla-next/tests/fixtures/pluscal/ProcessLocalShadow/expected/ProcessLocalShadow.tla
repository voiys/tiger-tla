---- MODULE ProcessLocalShadow ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcessLocalShadow
variables total = 0;
process A \in {1, 2}
variable v = self;
begin
  a1: total := total + v;
  a2: v := total;
end process
process B = 3
variable v = 10;
begin
  b1: total := total + v;
end process
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "1c99ef04" /\ chksum(tla) = "ca0d5567")
\* Process variable v of process A at line 8 col 10 changed to v_
VARIABLES pc, total, v_, v

vars == << pc, total, v_, v >>

ProcSet == ({1, 2}) \cup {3}

Init == (* Global variables *)
        /\ total = 0
        (* Process A *)
        /\ v_ = [self \in {1, 2} |-> self]
        (* Process B *)
        /\ v = 10
        /\ pc = [self \in ProcSet |-> CASE self \in {1, 2} -> "a1"
                                        [] self = 3 -> "b1"]

a1(self) == /\ pc[self] = "a1"
            /\ total' = total + v_[self]
            /\ pc' = [pc EXCEPT ![self] = "a2"]
            /\ UNCHANGED << v_, v >>

a2(self) == /\ pc[self] = "a2"
            /\ v_' = [v_ EXCEPT ![self] = total]
            /\ pc' = [pc EXCEPT ![self] = "Done"]
            /\ UNCHANGED << total, v >>

A(self) == a1(self) \/ a2(self)

b1 == /\ pc[3] = "b1"
      /\ total' = total + v
      /\ pc' = [pc EXCEPT ![3] = "Done"]
      /\ UNCHANGED << v_, v >>

B == b1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == B
           \/ (\E self \in {1, 2}: A(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
