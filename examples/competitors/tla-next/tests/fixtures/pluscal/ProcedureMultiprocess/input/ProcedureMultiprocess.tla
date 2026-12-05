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

====
