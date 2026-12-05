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
\* BEGIN TRANSLATION (chksum(pcal) = "3102f0ba" /\ chksum(tla) = "7ccdb0a5")
CONSTANT defaultInitValue
VARIABLES pc, log, stack, who, what, entry

vars == << pc, log, stack, who, what, entry >>

ProcSet == ({"a", "b"}) \cup {"s"}

Init == (* Global variables *)
        /\ log = <<>>
        (* Procedure Note *)
        /\ who = [ self \in ProcSet |-> defaultInitValue]
        /\ what = [ self \in ProcSet |-> defaultInitValue]
        /\ entry = [ self \in ProcSet |-> defaultInitValue]
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self \in {"a", "b"} -> "p1"
                                        [] self = "s" -> "s1"]

n1(self) == /\ pc[self] = "n1"
            /\ entry' = [entry EXCEPT ![self] = <<who[self], what[self]>>]
            /\ pc' = [pc EXCEPT ![self] = "n2"]
            /\ UNCHANGED << log, stack, who, what >>

n2(self) == /\ pc[self] = "n2"
            /\ log' = Append(log, entry[self])
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ entry' = [entry EXCEPT ![self] = Head(stack[self]).entry]
            /\ who' = [who EXCEPT ![self] = Head(stack[self]).who]
            /\ what' = [what EXCEPT ![self] = Head(stack[self]).what]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]

Note(self) == n1(self) \/ n2(self)

p1(self) == /\ pc[self] = "p1"
            /\ /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Note",
                                                        pc        |->  "p2",
                                                        entry     |->  entry[self],
                                                        who       |->  who[self],
                                                        what      |->  what[self] ] >>
                                                    \o stack[self]]
               /\ what' = [what EXCEPT ![self] = 1]
               /\ who' = [who EXCEPT ![self] = self]
            /\ entry' = [entry EXCEPT ![self] = defaultInitValue]
            /\ pc' = [pc EXCEPT ![self] = "n1"]
            /\ log' = log

p2(self) == /\ pc[self] = "p2"
            /\ /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Note",
                                                        pc        |->  "Done",
                                                        entry     |->  entry[self],
                                                        who       |->  who[self],
                                                        what      |->  what[self] ] >>
                                                    \o stack[self]]
               /\ what' = [what EXCEPT ![self] = 2]
               /\ who' = [who EXCEPT ![self] = self]
            /\ entry' = [entry EXCEPT ![self] = defaultInitValue]
            /\ pc' = [pc EXCEPT ![self] = "n1"]
            /\ log' = log

Pair(self) == p1(self) \/ p2(self)

s1 == /\ pc["s"] = "s1"
      /\ /\ stack' = [stack EXCEPT !["s"] = << [ procedure |->  "Note",
                                                 pc        |->  "Done",
                                                 entry     |->  entry["s"],
                                                 who       |->  who["s"],
                                                 what      |->  what["s"] ] >>
                                             \o stack["s"]]
         /\ what' = [what EXCEPT !["s"] = 0]
         /\ who' = [who EXCEPT !["s"] = "s"]
      /\ entry' = [entry EXCEPT !["s"] = defaultInitValue]
      /\ pc' = [pc EXCEPT !["s"] = "n1"]
      /\ log' = log

Solo == s1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Solo
           \/ (\E self \in ProcSet: Note(self))
           \/ (\E self \in {"a", "b"}: Pair(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
