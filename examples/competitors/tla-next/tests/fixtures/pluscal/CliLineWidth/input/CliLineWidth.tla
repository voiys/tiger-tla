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

====
