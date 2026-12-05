---- MODULE OmitPcMultiprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--fair algorithm OmitPcMultiprocess {
  variables x = 0;
  fair process (Up \in 1..2) {
    u: while (TRUE) { await x < 3; x := x + 1 }
  }
  process (Down = 0) {
    d: while (TRUE) { await x > 0; x := x - 1 }
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "7c28162a" /\ chksum(tla) = "6e7e5874")
VARIABLE x

vars == << x >>

ProcSet == (1..2) \cup {0}

Init == (* Global variables *)
        /\ x = 0

Up(self) == /\ x < 3
            /\ x' = x + 1

Down == /\ x > 0
        /\ x' = x - 1

Next == Down
           \/ (\E self \in 1..2: Up(self))

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(Next)
        /\ \A self \in 1..2 : WF_vars(Up(self))

\* END TRANSLATION 

====
