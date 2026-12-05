---- MODULE MacroWith ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm MacroWith
variables pool = {1, 2, 3}, taken = {};
macro Take(from, into)
begin
  with e \in from do
    from := from \ {e};
    into := into \cup {e};
  end with;
end macro
begin
  t1: while pool /= {} do
        Take(pool, taken);
      end while;
end algorithm
*)

====
