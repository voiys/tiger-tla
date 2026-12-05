---- MODULE ProcedureTailCall ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcedureTailCall
variable result = 0;
procedure Finish(b = 0)
variable temp = b;
begin
  finish: result := temp;
          return;
end procedure
procedure Start(a = 0)
variable saved = a + 1;
begin
  start: call Finish(saved);
         return;
end procedure
process Worker \in {1, 2}
begin
  work: call Start(self);
end process
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "93de7596" /\ chksum(tla) = "85f7c4da")
VARIABLES pc, result, stack, b, temp, a, saved

vars == << pc, result, stack, b, temp, a, saved >>

ProcSet == ({1, 2})

Init == (* Global variables *)
        /\ result = 0
        (* Procedure Finish *)
        /\ b = [ self \in ProcSet |-> 0]
        /\ temp = [ self \in ProcSet |-> b[self]]
        (* Procedure Start *)
        /\ a = [ self \in ProcSet |-> 0]
        /\ saved = [ self \in ProcSet |-> a[self] + 1]
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> "work"]

finish(self) == /\ pc[self] = "finish"
                /\ result' = temp[self]
                /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                /\ temp' = [temp EXCEPT ![self] = Head(stack[self]).temp]
                /\ b' = [b EXCEPT ![self] = Head(stack[self]).b]
                /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                /\ UNCHANGED << a, saved >>

Finish(self) == finish(self)

start(self) == /\ pc[self] = "start"
               /\ /\ b' = [b EXCEPT ![self] = saved[self]]
                  /\ saved' = [saved EXCEPT ![self] = Head(stack[self]).saved]
                  /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Finish",
                                                           pc        |->  Head(stack[self]).pc,
                                                           temp      |->  temp[self],
                                                           b         |->  b[self] ] >>
                                                       \o Tail(stack[self])]
               /\ temp' = [temp EXCEPT ![self] = b'[self]]
               /\ pc' = [pc EXCEPT ![self] = "finish"]
               /\ UNCHANGED << result, a >>

Start(self) == start(self)

work(self) == /\ pc[self] = "work"
              /\ /\ a' = [a EXCEPT ![self] = self]
                 /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Start",
                                                          pc        |->  "Done",
                                                          saved     |->  saved[self],
                                                          a         |->  a[self] ] >>
                                                      \o stack[self]]
              /\ saved' = [saved EXCEPT ![self] = a'[self] + 1]
              /\ pc' = [pc EXCEPT ![self] = "start"]
              /\ UNCHANGED << result, b, temp >>

Worker(self) == work(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in ProcSet: Finish(self) \/ Start(self))
           \/ (\E self \in {1, 2}: Worker(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
