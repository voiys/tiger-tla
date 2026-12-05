---- MODULE ProcedureMultiprocess ----
EXTENDS Naturals, Sequences, TLC
CONSTANT N

(*
--algorithm ProcedureMultiprocess {
  variables lock = 0, shared = 0;
  procedure Acquire() {
    acq: await lock = 0;
         lock := self;
         return
  }
  procedure Release(expect) {
    rel: assert lock = expect;
         lock := 0;
         return
  }
  process (Client \in 1..N)
    variable rounds = 0;
  {
    c1: while (rounds < 2) {
          call Acquire();
    c2:   shared := shared + 1;
          call Release(self);
    c3:   rounds := rounds + 1
        }
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "cf4c2f0d" /\ chksum(tla) = "1c10040e")
CONSTANT defaultInitValue
VARIABLES pc, lock, shared, stack, expect, rounds

vars == << pc, lock, shared, stack, expect, rounds >>

ProcSet == (1..N)

Init == (* Global variables *)
        /\ lock = 0
        /\ shared = 0
        (* Procedure Release *)
        /\ expect = [ self \in ProcSet |-> defaultInitValue]
        (* Process Client *)
        /\ rounds = [self \in 1..N |-> 0]
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> "c1"]

acq(self) == /\ pc[self] = "acq"
             /\ lock = 0
             /\ lock' = self
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << shared, expect, rounds >>

Acquire(self) == acq(self)

rel(self) == /\ pc[self] = "rel"
             /\ Assert(lock = expect[self], 
                       "Failure of assertion at line 14, column 10.")
             /\ lock' = 0
             /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
             /\ expect' = [expect EXCEPT ![self] = Head(stack[self]).expect]
             /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
             /\ UNCHANGED << shared, rounds >>

Release(self) == rel(self)

c1(self) == /\ pc[self] = "c1"
            /\ IF rounds[self] < 2
                  THEN /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Acquire",
                                                                pc        |->  "c2" ] >>
                                                            \o stack[self]]
                       /\ pc' = [pc EXCEPT ![self] = "acq"]
                  ELSE /\ pc' = [pc EXCEPT ![self] = "Done"]
                       /\ stack' = stack
            /\ UNCHANGED << lock, shared, expect, rounds >>

c2(self) == /\ pc[self] = "c2"
            /\ shared' = shared + 1
            /\ /\ expect' = [expect EXCEPT ![self] = self]
               /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Release",
                                                        pc        |->  "c3",
                                                        expect    |->  expect[self] ] >>
                                                    \o stack[self]]
            /\ pc' = [pc EXCEPT ![self] = "rel"]
            /\ UNCHANGED << lock, rounds >>

c3(self) == /\ pc[self] = "c3"
            /\ rounds' = [rounds EXCEPT ![self] = rounds[self] + 1]
            /\ pc' = [pc EXCEPT ![self] = "c1"]
            /\ UNCHANGED << lock, shared, stack, expect >>

Client(self) == c1(self) \/ c2(self) \/ c3(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in ProcSet: Acquire(self) \/ Release(self))
           \/ (\E self \in 1..N: Client(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
