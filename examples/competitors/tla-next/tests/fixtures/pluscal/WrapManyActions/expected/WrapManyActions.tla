---- MODULE WrapManyActions ----
EXTENDS Naturals, TLC

CONSTANTS Readers, Writers

(* --algorithm WrapManyActions
variables value = 0, version = 0, reads = 0;

procedure refreshCachedValue()
begin
  refreshCachedValue_step1: reads := reads + 1;
  refreshCachedValue_step2: reads := reads + 2;
  refreshCachedValue_step3: reads := reads + 3;
  refreshCachedValue_step4: reads := reads + 4;
  refreshCachedValue_step5: reads := reads + 5;
  refreshCachedValue_step6: reads := reads + 6;
  refreshCachedValue_done: return;
end procedure;

procedure bumpVersionCounter()
begin
  bumpVersionCounter_step1: reads := reads + 1;
  bumpVersionCounter_step2: reads := reads + 2;
  bumpVersionCounter_step3: reads := reads + 3;
  bumpVersionCounter_step4: reads := reads + 4;
  bumpVersionCounter_done: return;
end procedure;

procedure validate()
begin
  validate_step1: reads := reads + 1;
  validate_step2: reads := reads + 2;
  validate_step3: reads := reads + 3;
  validate_done: return;
end procedure;

fair process Reader \in Readers
begin
  reader_action_1: call refreshCachedValue();
  reader_action_2: call validate();
  reader_action_3: value := value + 2;
  reader_action_4: value := value + 3;
  reader_action_5: value := value + 4;
  reader_action_6: value := value + 5;
  reader_action_7: value := value + 6;
  reader_action_8: value := value + 7;
end process;

fair process Writer \in Writers
begin
  writer_action_1: call bumpVersionCounter();
  writer_action_2: value := value + 1;
  writer_action_3: value := value + 2;
  writer_action_4: value := value + 3;
  writer_action_5: value := value + 4;
  writer_action_6: value := value + 5;
  writer_action_7: value := value + 6;
  writer_action_8: value := value + 7;
end process;

process Auditor = "auditor"
begin
  audit_1: assert version >= 0 /\ value >= 0 /\ reads >= 0;
  audit_2: assert version >= 0 /\ value >= 0 /\ reads >= 1;
  audit_3: assert version >= 0 /\ value >= 0 /\ reads >= 2;
  audit_4: assert version >= 0 /\ value >= 0 /\ reads >= 3;
  audit_5: assert version >= 0 /\ value >= 0 /\ reads >= 4;
end process;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "255b56bb" /\ chksum(tla) = "5737bf12")
VARIABLES pc, value, version, reads, stack

vars == << pc, value, version, reads, stack >>

ProcSet == (Readers) \cup (Writers) \cup {"auditor"}

Init == (* Global variables *)
        /\ value = 0
        /\ version = 0
        /\ reads = 0
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self \in Readers -> "reader_action_1"
                                        [] self \in Writers -> "writer_action_1"
                                        [] self = "auditor" -> "audit_1"]

refreshCachedValue_step1(self) == /\ pc[self] = "refreshCachedValue_step1"
                                  /\ reads' = reads + 1
                                  /\ pc' = [pc EXCEPT ![self] = "refreshCachedValue_step2"]
                                  /\ UNCHANGED << value, 
                                                  version, 
                                                  stack >>

refreshCachedValue_step2(self) == /\ pc[self] = "refreshCachedValue_step2"
                                  /\ reads' = reads + 2
                                  /\ pc' = [pc EXCEPT ![self] = "refreshCachedValue_step3"]
                                  /\ UNCHANGED << value, 
                                                  version, 
                                                  stack >>

refreshCachedValue_step3(self) == /\ pc[self] = "refreshCachedValue_step3"
                                  /\ reads' = reads + 3
                                  /\ pc' = [pc EXCEPT ![self] = "refreshCachedValue_step4"]
                                  /\ UNCHANGED << value, 
                                                  version, 
                                                  stack >>

refreshCachedValue_step4(self) == /\ pc[self] = "refreshCachedValue_step4"
                                  /\ reads' = reads + 4
                                  /\ pc' = [pc EXCEPT ![self] = "refreshCachedValue_step5"]
                                  /\ UNCHANGED << value, 
                                                  version, 
                                                  stack >>

refreshCachedValue_step5(self) == /\ pc[self] = "refreshCachedValue_step5"
                                  /\ reads' = reads + 5
                                  /\ pc' = [pc EXCEPT ![self] = "refreshCachedValue_step6"]
                                  /\ UNCHANGED << value, 
                                                  version, 
                                                  stack >>

refreshCachedValue_step6(self) == /\ pc[self] = "refreshCachedValue_step6"
                                  /\ reads' = reads + 6
                                  /\ pc' = [pc EXCEPT ![self] = "refreshCachedValue_done"]
                                  /\ UNCHANGED << value, 
                                                  version, 
                                                  stack >>

refreshCachedValue_done(self) == /\ pc[self] = "refreshCachedValue_done"
                                 /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                                 /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                                 /\ UNCHANGED << value, 
                                                 version, 
                                                 reads >>

refreshCachedValue(self) == refreshCachedValue_step1(self)
                               \/ refreshCachedValue_step2(self)
                               \/ refreshCachedValue_step3(self)
                               \/ refreshCachedValue_step4(self)
                               \/ refreshCachedValue_step5(self)
                               \/ refreshCachedValue_step6(self)
                               \/ refreshCachedValue_done(self)

bumpVersionCounter_step1(self) == /\ pc[self] = "bumpVersionCounter_step1"
                                  /\ reads' = reads + 1
                                  /\ pc' = [pc EXCEPT ![self] = "bumpVersionCounter_step2"]
                                  /\ UNCHANGED << value, 
                                                  version, 
                                                  stack >>

bumpVersionCounter_step2(self) == /\ pc[self] = "bumpVersionCounter_step2"
                                  /\ reads' = reads + 2
                                  /\ pc' = [pc EXCEPT ![self] = "bumpVersionCounter_step3"]
                                  /\ UNCHANGED << value, 
                                                  version, 
                                                  stack >>

bumpVersionCounter_step3(self) == /\ pc[self] = "bumpVersionCounter_step3"
                                  /\ reads' = reads + 3
                                  /\ pc' = [pc EXCEPT ![self] = "bumpVersionCounter_step4"]
                                  /\ UNCHANGED << value, 
                                                  version, 
                                                  stack >>

bumpVersionCounter_step4(self) == /\ pc[self] = "bumpVersionCounter_step4"
                                  /\ reads' = reads + 4
                                  /\ pc' = [pc EXCEPT ![self] = "bumpVersionCounter_done"]
                                  /\ UNCHANGED << value, 
                                                  version, 
                                                  stack >>

bumpVersionCounter_done(self) == /\ pc[self] = "bumpVersionCounter_done"
                                 /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                                 /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                                 /\ UNCHANGED << value, 
                                                 version, 
                                                 reads >>

bumpVersionCounter(self) == bumpVersionCounter_step1(self)
                               \/ bumpVersionCounter_step2(self)
                               \/ bumpVersionCounter_step3(self)
                               \/ bumpVersionCounter_step4(self)
                               \/ bumpVersionCounter_done(self)

validate_step1(self) == /\ pc[self] = "validate_step1"
                        /\ reads' = reads + 1
                        /\ pc' = [pc EXCEPT ![self] = "validate_step2"]
                        /\ UNCHANGED << value, version, 
                                        stack >>

validate_step2(self) == /\ pc[self] = "validate_step2"
                        /\ reads' = reads + 2
                        /\ pc' = [pc EXCEPT ![self] = "validate_step3"]
                        /\ UNCHANGED << value, version, 
                                        stack >>

validate_step3(self) == /\ pc[self] = "validate_step3"
                        /\ reads' = reads + 3
                        /\ pc' = [pc EXCEPT ![self] = "validate_done"]
                        /\ UNCHANGED << value, version, 
                                        stack >>

validate_done(self) == /\ pc[self] = "validate_done"
                       /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                       /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                       /\ UNCHANGED << value, version, reads >>

validate(self) == validate_step1(self)
                     \/ validate_step2(self)
                     \/ validate_step3(self)
                     \/ validate_done(self)

reader_action_1(self) == /\ pc[self] = "reader_action_1"
                         /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "refreshCachedValue",
                                                                  pc        |->  "reader_action_2" ] >>
                                                              \o stack[self]]
                         /\ pc' = [pc EXCEPT ![self] = "refreshCachedValue_step1"]
                         /\ UNCHANGED << value, version, 
                                         reads >>

reader_action_2(self) == /\ pc[self] = "reader_action_2"
                         /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "validate",
                                                                  pc        |->  "reader_action_3" ] >>
                                                              \o stack[self]]
                         /\ pc' = [pc EXCEPT ![self] = "validate_step1"]
                         /\ UNCHANGED << value, version, 
                                         reads >>

reader_action_3(self) == /\ pc[self] = "reader_action_3"
                         /\ value' = value + 2
                         /\ pc' = [pc EXCEPT ![self] = "reader_action_4"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

reader_action_4(self) == /\ pc[self] = "reader_action_4"
                         /\ value' = value + 3
                         /\ pc' = [pc EXCEPT ![self] = "reader_action_5"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

reader_action_5(self) == /\ pc[self] = "reader_action_5"
                         /\ value' = value + 4
                         /\ pc' = [pc EXCEPT ![self] = "reader_action_6"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

reader_action_6(self) == /\ pc[self] = "reader_action_6"
                         /\ value' = value + 5
                         /\ pc' = [pc EXCEPT ![self] = "reader_action_7"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

reader_action_7(self) == /\ pc[self] = "reader_action_7"
                         /\ value' = value + 6
                         /\ pc' = [pc EXCEPT ![self] = "reader_action_8"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

reader_action_8(self) == /\ pc[self] = "reader_action_8"
                         /\ value' = value + 7
                         /\ pc' = [pc EXCEPT ![self] = "Done"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

Reader(self) == reader_action_1(self)
                   \/ reader_action_2(self)
                   \/ reader_action_3(self)
                   \/ reader_action_4(self)
                   \/ reader_action_5(self)
                   \/ reader_action_6(self)
                   \/ reader_action_7(self)
                   \/ reader_action_8(self)

writer_action_1(self) == /\ pc[self] = "writer_action_1"
                         /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "bumpVersionCounter",
                                                                  pc        |->  "writer_action_2" ] >>
                                                              \o stack[self]]
                         /\ pc' = [pc EXCEPT ![self] = "bumpVersionCounter_step1"]
                         /\ UNCHANGED << value, version, 
                                         reads >>

writer_action_2(self) == /\ pc[self] = "writer_action_2"
                         /\ value' = value + 1
                         /\ pc' = [pc EXCEPT ![self] = "writer_action_3"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

writer_action_3(self) == /\ pc[self] = "writer_action_3"
                         /\ value' = value + 2
                         /\ pc' = [pc EXCEPT ![self] = "writer_action_4"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

writer_action_4(self) == /\ pc[self] = "writer_action_4"
                         /\ value' = value + 3
                         /\ pc' = [pc EXCEPT ![self] = "writer_action_5"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

writer_action_5(self) == /\ pc[self] = "writer_action_5"
                         /\ value' = value + 4
                         /\ pc' = [pc EXCEPT ![self] = "writer_action_6"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

writer_action_6(self) == /\ pc[self] = "writer_action_6"
                         /\ value' = value + 5
                         /\ pc' = [pc EXCEPT ![self] = "writer_action_7"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

writer_action_7(self) == /\ pc[self] = "writer_action_7"
                         /\ value' = value + 6
                         /\ pc' = [pc EXCEPT ![self] = "writer_action_8"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

writer_action_8(self) == /\ pc[self] = "writer_action_8"
                         /\ value' = value + 7
                         /\ pc' = [pc EXCEPT ![self] = "Done"]
                         /\ UNCHANGED << version, reads, 
                                         stack >>

Writer(self) == writer_action_1(self)
                   \/ writer_action_2(self)
                   \/ writer_action_3(self)
                   \/ writer_action_4(self)
                   \/ writer_action_5(self)
                   \/ writer_action_6(self)
                   \/ writer_action_7(self)
                   \/ writer_action_8(self)

audit_1 == /\ pc["auditor"] = "audit_1"
           /\ Assert(version >= 0 /\ value >= 0 /\ reads >= 0, 
                     "Failure of assertion at line 63, column 12.")
           /\ pc' = [pc EXCEPT !["auditor"] = "audit_2"]
           /\ UNCHANGED << value, version, reads, stack >>

audit_2 == /\ pc["auditor"] = "audit_2"
           /\ Assert(version >= 0 /\ value >= 0 /\ reads >= 1, 
                     "Failure of assertion at line 64, column 12.")
           /\ pc' = [pc EXCEPT !["auditor"] = "audit_3"]
           /\ UNCHANGED << value, version, reads, stack >>

audit_3 == /\ pc["auditor"] = "audit_3"
           /\ Assert(version >= 0 /\ value >= 0 /\ reads >= 2, 
                     "Failure of assertion at line 65, column 12.")
           /\ pc' = [pc EXCEPT !["auditor"] = "audit_4"]
           /\ UNCHANGED << value, version, reads, stack >>

audit_4 == /\ pc["auditor"] = "audit_4"
           /\ Assert(version >= 0 /\ value >= 0 /\ reads >= 3, 
                     "Failure of assertion at line 66, column 12.")
           /\ pc' = [pc EXCEPT !["auditor"] = "audit_5"]
           /\ UNCHANGED << value, version, reads, stack >>

audit_5 == /\ pc["auditor"] = "audit_5"
           /\ Assert(version >= 0 /\ value >= 0 /\ reads >= 4, 
                     "Failure of assertion at line 67, column 12.")
           /\ pc' = [pc EXCEPT !["auditor"] = "Done"]
           /\ UNCHANGED << value, version, reads, stack >>

Auditor == audit_1 \/ audit_2 \/ audit_3 \/ audit_4
              \/ audit_5

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Auditor
           \/ (\E self \in ProcSet:  \/ 
                                     \/ refreshCachedValue(self)
                                     \/ bumpVersionCounter(self)
                                     \/ validate(self))
           \/ (\E self \in Readers: Reader(self))
           \/ (\E self \in Writers: Writer(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in Readers : /\ WF_vars(Reader(self))
                                 /\ WF_vars(refreshCachedValue(self))                                 /\ WF_vars(validate(self))
        /\ \A self \in Writers : /\ WF_vars(Writer(self))
                                 /\ WF_vars(bumpVersionCounter(self))

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
====
