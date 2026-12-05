---- MODULE EitherC ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm EitherC {
  variables chan = <<>>, lost = 0;
  process (Net = "net") {
    n: while (TRUE) {
         either { await Len(chan) < 2; chan := Append(chan, "m") }
         or     { await chan /= <<>>; chan := Tail(chan); lost := lost + 1 }
         or     { await chan /= <<>>; chan := Tail(chan) }
       }
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "f5825c38" /\ chksum(tla) = "39dc5f08")
VARIABLES chan, lost

vars == << chan, lost >>

ProcSet == {"net"}

Init == (* Global variables *)
        /\ chan = <<>>
        /\ lost = 0

Net == \/ /\ Len(chan) < 2
          /\ chan' = Append(chan, "m")
          /\ lost' = lost
       \/ /\ chan /= <<>>
          /\ chan' = Tail(chan)
          /\ lost' = lost + 1
       \/ /\ chan /= <<>>
          /\ chan' = Tail(chan)
          /\ lost' = lost

Next == Net

Spec == Init /\ [][Next]_vars

\* END TRANSLATION 

====
