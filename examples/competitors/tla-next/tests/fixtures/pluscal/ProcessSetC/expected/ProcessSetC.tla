---- MODULE ProcessSetC ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcessSetC {
  variables queue = <<>>;
  process (Producer \in {"p1", "p2"})
    variable n = 0;
  {
    p: while (n < 2) { queue := Append(queue, self); n := n + 1 }
  }
  process (Consumer = "c")
    variable got = <<>>;
  {
    c: while (TRUE) {
         await queue /= <<>>;
         got := Append(got, Head(queue));
         queue := Tail(queue)
       }
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "f4f729e3" /\ chksum(tla) = "aaee2180")
VARIABLES pc, queue, n, got

vars == << pc, queue, n, got >>

ProcSet == ({"p1", "p2"}) \cup {"c"}

Init == (* Global variables *)
        /\ queue = <<>>
        (* Process Producer *)
        /\ n = [self \in {"p1", "p2"} |-> 0]
        (* Process Consumer *)
        /\ got = <<>>
        /\ pc = [self \in ProcSet |-> CASE self \in {"p1", "p2"} -> "p"
                                        [] self = "c" -> "c"]

p(self) == /\ pc[self] = "p"
           /\ IF n[self] < 2
                 THEN /\ queue' = Append(queue, self)
                      /\ n' = [n EXCEPT ![self] = n[self] + 1]
                      /\ pc' = [pc EXCEPT ![self] = "p"]
                 ELSE /\ pc' = [pc EXCEPT ![self] = "Done"]
                      /\ UNCHANGED << queue, n >>
           /\ got' = got

Producer(self) == p(self)

c == /\ pc["c"] = "c"
     /\ queue /= <<>>
     /\ got' = Append(got, Head(queue))
     /\ queue' = Tail(queue)
     /\ pc' = [pc EXCEPT !["c"] = "c"]
     /\ n' = n

Consumer == c

Next == Consumer
           \/ (\E self \in {"p1", "p2"}: Producer(self))

Spec == Init /\ [][Next]_vars

\* END TRANSLATION 

====
