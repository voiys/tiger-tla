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

====
