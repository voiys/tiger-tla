---- MODULE WrapProcesses ----
EXTENDS Naturals, Sequences, TLC

CONSTANTS ProducersWithLongName, ConsumersWithLongName, AnotherVeryLongConstantName

(* --algorithm WrapProcesses
variables sharedQueueWithLongName = <<>>, totalProducedWithLongName = 0, totalConsumedWithLongName = 0;

procedure LongProcedureName(firstParameterWithLongName = 0, secondParameterWithLongName = <<>>, third = {})
variables procedureLocalWithLongName = firstParameterWithLongName + 1, anotherProcedureLocal = secondParameterWithLongName;
begin
  procStepOneWithLongLabel:
    sharedQueueWithLongName := Append(sharedQueueWithLongName, procedureLocalWithLongName + firstParameterWithLongName);
    totalProducedWithLongName := totalProducedWithLongName + 1;
  procStepTwo:
    return;
end procedure;

fair process producerProcessWithLongName \in ProducersWithLongName
variables producerLocalVariableWithLongName = 0, producerSecondLocal = [k \in ProducersWithLongName |-> 0];
begin
  producerLabelNumberOne:
    call LongProcedureName(self, <<self, self, self>>, {self});
  producerLabelNumberTwo:
    producerLocalVariableWithLongName := producerLocalVariableWithLongName + totalProducedWithLongName + 1000;
    producerSecondLocal[self] := producerSecondLocal[self] + 1;
end process;

fair+ process consumerProcessWithLongName \in ConsumersWithLongName
variables consumerLocalVariableWithLongName = <<>>;
begin
  consumerLabelNumberOne:-
    await sharedQueueWithLongName # <<>>;
    consumerLocalVariableWithLongName := Append(consumerLocalVariableWithLongName, Head(sharedQueueWithLongName));
    sharedQueueWithLongName := Tail(sharedQueueWithLongName);
  consumerLabelNumberTwo:+
    totalConsumedWithLongName := totalConsumedWithLongName + 1;
end process;

process singletonProcessWithAVeryLongIdentifier = AnotherVeryLongConstantName
begin
  singletonLabelOne:
    await totalConsumedWithLongName > 0 /\ totalProducedWithLongName > 0 /\ sharedQueueWithLongName = <<>>;
end process;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "e901c6af" /\ chksum(tla) = "af35b60a")
VARIABLES pc, sharedQueueWithLongName, 
          totalProducedWithLongName, 
          totalConsumedWithLongName, stack, 
          firstParameterWithLongName, 
          secondParameterWithLongName, third, 
          procedureLocalWithLongName, anotherProcedureLocal, 
          producerLocalVariableWithLongName, 
          producerSecondLocal, 
          consumerLocalVariableWithLongName

vars == << pc, sharedQueueWithLongName, 
           totalProducedWithLongName, 
           totalConsumedWithLongName, stack, 
           firstParameterWithLongName, 
           secondParameterWithLongName, third, 
           procedureLocalWithLongName, 
           anotherProcedureLocal, 
           producerLocalVariableWithLongName, 
           producerSecondLocal, 
           consumerLocalVariableWithLongName >>

ProcSet == (ProducersWithLongName) \cup (ConsumersWithLongName) \cup {AnotherVeryLongConstantName}

Init == (* Global variables *)
        /\ sharedQueueWithLongName = <<>>
        /\ totalProducedWithLongName = 0
        /\ totalConsumedWithLongName = 0
        (* Procedure LongProcedureName *)
        /\ firstParameterWithLongName = [ self \in ProcSet |-> 0]
        /\ secondParameterWithLongName = [ self \in ProcSet |-> <<>>]
        /\ third = [ self \in ProcSet |-> {}]
        /\ procedureLocalWithLongName = [ self \in ProcSet |-> firstParameterWithLongName[self] + 1]
        /\ anotherProcedureLocal = [ self \in ProcSet |-> secondParameterWithLongName[self]]
        (* Process producerProcessWithLongName *)
        /\ producerLocalVariableWithLongName = [self \in ProducersWithLongName |-> 0]
        /\ producerSecondLocal = [self \in ProducersWithLongName |-> [k \in ProducersWithLongName |-> 0]]
        (* Process consumerProcessWithLongName *)
        /\ consumerLocalVariableWithLongName = [self \in ConsumersWithLongName |-> <<>>]
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self \in ProducersWithLongName -> "producerLabelNumberOne"
                                        [] self \in ConsumersWithLongName -> "consumerLabelNumberOne"
                                        [] self = AnotherVeryLongConstantName -> "singletonLabelOne"]

procStepOneWithLongLabel(self) == /\ pc[self] = "procStepOneWithLongLabel"
                                  /\ sharedQueueWithLongName' = Append(sharedQueueWithLongName, procedureLocalWithLongName[self] + firstParameterWithLongName[self])
                                  /\ totalProducedWithLongName' = totalProducedWithLongName + 1
                                  /\ pc' = [pc EXCEPT ![self] = "procStepTwo"]
                                  /\ UNCHANGED << totalConsumedWithLongName, 
                                                  stack, 
                                                  firstParameterWithLongName, 
                                                  secondParameterWithLongName, 
                                                  third, 
                                                  procedureLocalWithLongName, 
                                                  anotherProcedureLocal, 
                                                  producerLocalVariableWithLongName, 
                                                  producerSecondLocal, 
                                                  consumerLocalVariableWithLongName >>

procStepTwo(self) == /\ pc[self] = "procStepTwo"
                     /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
                     /\ procedureLocalWithLongName' = [procedureLocalWithLongName EXCEPT ![self] = Head(stack[self]).procedureLocalWithLongName]
                     /\ anotherProcedureLocal' = [anotherProcedureLocal EXCEPT ![self] = Head(stack[self]).anotherProcedureLocal]
                     /\ firstParameterWithLongName' = [firstParameterWithLongName EXCEPT ![self] = Head(stack[self]).firstParameterWithLongName]
                     /\ secondParameterWithLongName' = [secondParameterWithLongName EXCEPT ![self] = Head(stack[self]).secondParameterWithLongName]
                     /\ third' = [third EXCEPT ![self] = Head(stack[self]).third]
                     /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
                     /\ UNCHANGED << sharedQueueWithLongName, 
                                     totalProducedWithLongName, 
                                     totalConsumedWithLongName, 
                                     producerLocalVariableWithLongName, 
                                     producerSecondLocal, 
                                     consumerLocalVariableWithLongName >>

LongProcedureName(self) == procStepOneWithLongLabel(self)
                              \/ procStepTwo(self)

producerLabelNumberOne(self) == /\ pc[self] = "producerLabelNumberOne"
                                /\ /\ firstParameterWithLongName' = [firstParameterWithLongName EXCEPT ![self] = self]
                                   /\ secondParameterWithLongName' = [secondParameterWithLongName EXCEPT ![self] = <<self, self, self>>]
                                   /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "LongProcedureName",
                                                                            pc        |->  "producerLabelNumberTwo",
                                                                            procedureLocalWithLongName |->  procedureLocalWithLongName[self],
                                                                            anotherProcedureLocal |->  anotherProcedureLocal[self],
                                                                            firstParameterWithLongName |->  firstParameterWithLongName[self],
                                                                            secondParameterWithLongName |->  secondParameterWithLongName[self],
                                                                            third     |->  third[self] ] >>
                                                                        \o stack[self]]
                                   /\ third' = [third EXCEPT ![self] = {self}]
                                /\ procedureLocalWithLongName' = [procedureLocalWithLongName EXCEPT ![self] = firstParameterWithLongName'[self] + 1]
                                /\ anotherProcedureLocal' = [anotherProcedureLocal EXCEPT ![self] = secondParameterWithLongName'[self]]
                                /\ pc' = [pc EXCEPT ![self] = "procStepOneWithLongLabel"]
                                /\ UNCHANGED << sharedQueueWithLongName, 
                                                totalProducedWithLongName, 
                                                totalConsumedWithLongName, 
                                                producerLocalVariableWithLongName, 
                                                producerSecondLocal, 
                                                consumerLocalVariableWithLongName >>

producerLabelNumberTwo(self) == /\ pc[self] = "producerLabelNumberTwo"
                                /\ producerLocalVariableWithLongName' = [producerLocalVariableWithLongName EXCEPT ![self] = producerLocalVariableWithLongName[self] + totalProducedWithLongName + 1000]
                                /\ producerSecondLocal' = [producerSecondLocal EXCEPT ![self][self] = producerSecondLocal[self][self] + 1]
                                /\ pc' = [pc EXCEPT ![self] = "Done"]
                                /\ UNCHANGED << sharedQueueWithLongName, 
                                                totalProducedWithLongName, 
                                                totalConsumedWithLongName, 
                                                stack, 
                                                firstParameterWithLongName, 
                                                secondParameterWithLongName, 
                                                third, 
                                                procedureLocalWithLongName, 
                                                anotherProcedureLocal, 
                                                consumerLocalVariableWithLongName >>

producerProcessWithLongName(self) == producerLabelNumberOne(self)
                                        \/ producerLabelNumberTwo(self)

consumerLabelNumberOne(self) == /\ pc[self] = "consumerLabelNumberOne"
                                /\ sharedQueueWithLongName # <<>>
                                /\ consumerLocalVariableWithLongName' = [consumerLocalVariableWithLongName EXCEPT ![self] = Append(consumerLocalVariableWithLongName[self], Head(sharedQueueWithLongName))]
                                /\ sharedQueueWithLongName' = Tail(sharedQueueWithLongName)
                                /\ pc' = [pc EXCEPT ![self] = "consumerLabelNumberTwo"]
                                /\ UNCHANGED << totalProducedWithLongName, 
                                                totalConsumedWithLongName, 
                                                stack, 
                                                firstParameterWithLongName, 
                                                secondParameterWithLongName, 
                                                third, 
                                                procedureLocalWithLongName, 
                                                anotherProcedureLocal, 
                                                producerLocalVariableWithLongName, 
                                                producerSecondLocal >>

consumerLabelNumberTwo(self) == /\ pc[self] = "consumerLabelNumberTwo"
                                /\ totalConsumedWithLongName' = totalConsumedWithLongName + 1
                                /\ pc' = [pc EXCEPT ![self] = "Done"]
                                /\ UNCHANGED << sharedQueueWithLongName, 
                                                totalProducedWithLongName, 
                                                stack, 
                                                firstParameterWithLongName, 
                                                secondParameterWithLongName, 
                                                third, 
                                                procedureLocalWithLongName, 
                                                anotherProcedureLocal, 
                                                producerLocalVariableWithLongName, 
                                                producerSecondLocal, 
                                                consumerLocalVariableWithLongName >>

consumerProcessWithLongName(self) == consumerLabelNumberOne(self)
                                        \/ consumerLabelNumberTwo(self)

singletonLabelOne == /\ pc[AnotherVeryLongConstantName] = "singletonLabelOne"
                     /\ totalConsumedWithLongName > 0 /\ totalProducedWithLongName > 0 /\ sharedQueueWithLongName = <<>>
                     /\ pc' = [pc EXCEPT ![AnotherVeryLongConstantName] = "Done"]
                     /\ UNCHANGED << sharedQueueWithLongName, 
                                     totalProducedWithLongName, 
                                     totalConsumedWithLongName, 
                                     stack, 
                                     firstParameterWithLongName, 
                                     secondParameterWithLongName, 
                                     third, 
                                     procedureLocalWithLongName, 
                                     anotherProcedureLocal, 
                                     producerLocalVariableWithLongName, 
                                     producerSecondLocal, 
                                     consumerLocalVariableWithLongName >>

singletonProcessWithAVeryLongIdentifier == singletonLabelOne

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == singletonProcessWithAVeryLongIdentifier
           \/ (\E self \in ProcSet:  \/ 
                                     \/ LongProcedureName(self))
           \/ (\E self \in ProducersWithLongName: producerProcessWithLongName(self))
           \/ (\E self \in ConsumersWithLongName: consumerProcessWithLongName(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in ProducersWithLongName : /\ WF_vars(producerProcessWithLongName(self))
                                               /\ WF_vars(LongProcedureName(self))
        /\ \A self \in ConsumersWithLongName : SF_vars((pc[self] # "consumerLabelNumberOne") /\ consumerProcessWithLongName(self))
        /\ WF_vars(singletonProcessWithAVeryLongIdentifier)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
====
