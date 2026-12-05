---- MODULE CliLineWidth ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm WithP
variables s = {1, 2, 3}, chosen = 0, pair = <<0, 0>>;
begin
  w1: with v \in s do
        chosen := v;
      end with;
  w2: with v = chosen + 1 do
        chosen := v;
      end with;
  w3: with a \in s, b = a * 2 do
        pair := <<a, b>>;
      end with;
  w4: with a \in s do
        with b \in s \ {a} do
          if a < b then
            pair := <<a, b>>;
          else
            pair := <<b, a>>;
          end if;
        end with;
      end with;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "dde4e933" /\ chksum(tla) = "a6401062")
VARIABLES pc, s, chosen, pair

vars == << pc, s, chosen, pair >>

Init == (* Global variables *)
        /\ s = {1, 2, 3}
        /\ chosen = 0
        /\ pair = <<0, 0>>
        /\ pc = "w1"

w1 == /\ pc = "w1"
      /\ \E v \in s:
           chosen' = v
      /\ pc' = "w2"
      /\ UNCHANGED << s, pair >>

w2 == /\ pc = "w2"
      /\ LET v == chosen + 1 IN
           chosen' = v
      /\ pc' = "w3"
      /\ UNCHANGED << s, pair >>

w3 == /\ pc = "w3"
      /\ \E a \in s:
           LET b == a * 2 IN
             pair' = <<a, b>>
      /\ pc' = "w4"
      /\ UNCHANGED << s, chosen >>

w4 == /\ pc = "w4"
      /\ \E a \in s:
           \E b \in s \ {a}:
             IF a < b
                THEN /\ pair' = <<a, b>>
                ELSE /\ pair' = <<b, a>>
      /\ pc' = "Done"
      /\ UNCHANGED << s, chosen >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == w1 \/ w2 \/ w3 \/ w4
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
