---- MODULE PcalProc ----
EXTENDS Naturals, Sequences
(* --algorithm ProcTest {
  variables a = 1, b = 2;
  procedure Swap() {
    S1: a := b || b := a;
        return;
  }
  {
    L1: call Swap();
  }
} *)
\* BEGIN TRANSLATION
\* END TRANSLATION
TypeOK == a \in {1, 2} /\ b \in {1, 2}
====
