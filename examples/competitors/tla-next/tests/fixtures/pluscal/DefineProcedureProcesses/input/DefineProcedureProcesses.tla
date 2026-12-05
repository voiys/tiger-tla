---- MODULE DefineProcedureProcesses ----
EXTENDS Naturals, Sequences, TLC

CONSTANT N

(* --algorithm DefineProcedureProcesses {
  variables buffer = <<>>, produced = 0;
  define {
    Full == Len(buffer) >= 2
    Free(n) == 2 - Len(buffer) >= n
  }
  procedure put(v) {
    p1: await ~Full /\ Free(1);
        buffer := Append(buffer, v);
        produced := produced + 1;
    p2: return;
  }
  procedure take()
    variable got = 0; {
    t1: await buffer # <<>>;
        got := Head(buffer);
    t2: buffer := Tail(buffer);
        return;
  }
  process (Producer \in 1..N) {
    a: call put(self);
    b: skip;
  }
  process (Consumer = 0) {
    c: while (TRUE) {
         call take();
       }
  }
} *)
====
