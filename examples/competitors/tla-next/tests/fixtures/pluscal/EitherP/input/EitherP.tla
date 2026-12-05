---- MODULE EitherP ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm EitherP
variables x = 0, path = "";
begin
  e1: either
        x := 1; path := "a";
      or
        x := 2; path := "b";
      or
        await x > 5; path := "c";
      end either;
  e2: either
        x := x + 10;
  e3:   x := x + 100;
      or
        skip;
      end either;
  e4: assert x > 0;
end algorithm
*)

====
