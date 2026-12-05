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
====
