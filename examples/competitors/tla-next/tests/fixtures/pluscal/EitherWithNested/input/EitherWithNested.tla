---- MODULE EitherWithNested ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm EitherWithNested
variables x = 0, y = 0;
begin
  a: either
       with i \in 1..2 do
         either x := i; or y := i; end either;
       end with;
     or
       if x = 0 then
         with j \in {3, 4} do x := j; y := j; end with;
       end if;
     end either;
  b: assert x + y > 0;
end algorithm
*)

====
