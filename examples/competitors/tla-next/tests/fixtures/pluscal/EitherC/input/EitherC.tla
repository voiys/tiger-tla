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

====
