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
====
