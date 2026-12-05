---- MODULE ProcessTwoSets ----
EXTENDS Naturals, Sequences, TLC
CONSTANT Senders, Receivers

(*
--algorithm ProcessTwoSets {
  variables msgs = {}, acks = {};
  process (Sender \in Senders)
    variables sent = FALSE;
  {
    s1: msgs := msgs \cup {self}; sent := TRUE;
    s2: await self \in acks
  }
  process (Receiver \in Receivers)
    variables seen = {}, m;
  {
    r1: while (seen /= Senders) {
          with (x \in msgs \ seen) { m := x };
          seen := seen \cup {m};
    r2:   acks := acks \cup {m}
        }
  }
}
*)

====
