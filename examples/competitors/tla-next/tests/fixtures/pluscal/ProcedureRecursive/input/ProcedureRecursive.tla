---- MODULE ProcedureRecursive ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcedureRecursive
variables acc = 1, out = 0;
procedure Fact(n)
begin
  f1: if n <= 1 then
        out := acc;
        return;
      else
        acc := acc * n;
        call Fact(n - 1);
        return;
      end if;
end procedure
procedure Twice(k)
variable left = 2;
begin
  t1: while left > 0 do
        left := left - 1;
        call Fact(k);
  t2:   acc := 1;
      end while;
      return;
end procedure
begin
  main: call Twice(3);
  after: call Fact(2);
         goto done;
  skipped: out := 0;
  done: assert out = 2;
end algorithm
*)

====
