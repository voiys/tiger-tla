---- MODULE PcalMultiProc ----
EXTENDS Naturals
(* --algorithm MultiProc {
  variables x = 0;
  macro Inc() {
    x := x + 1;
  }
  fair process (P \in {1, 2}) {
    L1: Inc();
  }
} *)
\* BEGIN TRANSLATION
\* END TRANSLATION
TypeOK == x \in 0..2
====
