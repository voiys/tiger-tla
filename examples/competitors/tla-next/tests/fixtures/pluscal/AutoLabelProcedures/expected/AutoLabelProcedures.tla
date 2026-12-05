---- MODULE AutoLabelProcedures ----
EXTENDS Naturals, TLC

(* --algorithm AutoLabelProcedures
variables count = 0, flag = FALSE;

procedure Inc(by = 1)
begin
  count := count + by;
  if count > 2 then
    flag := TRUE;
  end if;
  return;
end procedure;

procedure Reset()
begin
  count := 0;
  return;
end procedure;

process Worker \in 1..2
begin
  call Inc(self);
  await flag;
  call Reset();
end process;

process Watcher = 0
begin
  while ~flag do
    skip;
  end while;
  count := count + 10;
end process;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "848b7e06" /\ chksum(tla) = "2c4a97c6")
VARIABLES pc, count, flag, stack, by

vars == << pc, count, flag, stack, by >>

ProcSet == (1..2) \cup {0}

Init == (* Global variables *)
        /\ count = 0
        /\ flag = FALSE
        (* Procedure Inc *)
        /\ by = [ self \in ProcSet |-> 1]
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self \in 1..2 -> "Lbl_1"
                                        [] self = 0 -> "Lbl_3"]

Lbl_4(self) == /\ pc[self] = "Lbl_4"
               /\ count' = count + by[self]
               /\ IF count' > 2
                     THEN /\ flag' = TRUE
                     ELSE /\ TRUE
                          /\ flag' = flag
               /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
               /\ by' = [by EXCEPT ![self] = Head(stack[self]).by]
               /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]

Inc(self) == Lbl_4(self)

Lbl_5(self) == /\ pc[self] = "Lbl_5"
               /\ count' = 0
               /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
               /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
               /\ UNCHANGED << flag, by >>

Reset(self) == Lbl_5(self)

Lbl_1(self) == /\ pc[self] = "Lbl_1"
               /\ /\ by' = [by EXCEPT ![self] = self]
                  /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Inc",
                                                           pc        |->  "Lbl_2",
                                                           by        |->  by[self] ] >>
                                                       \o stack[self]]
               /\ pc' = [pc EXCEPT ![self] = "Lbl_4"]
               /\ UNCHANGED << count, flag >>

Lbl_2(self) == /\ pc[self] = "Lbl_2"
               /\ flag
               /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Reset",
                                                        pc        |->  "Done" ] >>
                                                    \o stack[self]]
               /\ pc' = [pc EXCEPT ![self] = "Lbl_5"]
               /\ UNCHANGED << count, flag, by >>

Worker(self) == Lbl_1(self) \/ Lbl_2(self)

Lbl_3 == /\ pc[0] = "Lbl_3"
         /\ IF ~flag
               THEN /\ TRUE
                    /\ pc' = [pc EXCEPT ![0] = "Lbl_3"]
                    /\ count' = count
               ELSE /\ count' = count + 10
                    /\ pc' = [pc EXCEPT ![0] = "Done"]
         /\ UNCHANGED << flag, stack, by >>

Watcher == Lbl_3

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Watcher
           \/ (\E self \in ProcSet: Inc(self) \/ Reset(self))
           \/ (\E self \in 1..2: Worker(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
====
