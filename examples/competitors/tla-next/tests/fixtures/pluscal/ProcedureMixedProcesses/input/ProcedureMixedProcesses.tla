---- MODULE ProcedureMixedProcesses ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcedureMixedProcesses {
  variables log = <<>>;
  procedure Note(who, what)
    variable entry;
  {
    n1: entry := <<who, what>>;
    n2: log := Append(log, entry);
        return
  }
  process (Pair \in {"a", "b"}) {
    p1: call Note(self, 1);
    p2: call Note(self, 2)
  }
  process (Solo = "s") {
    s1: call Note("s", 0)
  }
}
*)

====
