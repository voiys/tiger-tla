---- MODULE CliSpecConflict ----
EXTENDS Naturals

(* --algorithm CliSpecConflict
variables x = 0;
begin
  loop: while TRUE do
          x := (x + 1) % 4;
        end while;
end algorithm; *)
====
