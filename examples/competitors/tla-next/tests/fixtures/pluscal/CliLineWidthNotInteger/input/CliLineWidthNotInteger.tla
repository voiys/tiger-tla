---- MODULE CliLineWidthNotInteger ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm GotoDone
variables x = 0;
begin
  loop: while TRUE do
          x := x + 1;
          if x > 2 then goto Done; end if;
        end while;
end algorithm
*)

====
