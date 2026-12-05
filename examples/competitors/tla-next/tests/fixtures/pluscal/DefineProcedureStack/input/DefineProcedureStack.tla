---- MODULE DefineProcedureStack ----
EXTENDS Naturals, Sequences, TLC

(* --algorithm DefineProcedureStack
variables x = 0, depth = 0;
define
  Calling == stack # <<>>
  AtTop == pc = "top"
  Twice(n) == 2 * n
end define;

macro bump(v) begin
  x := Twice(v);
end macro;

procedure Rec(n = 0)
variables y = 1;
begin
  r1: if n > 0 then
        depth := depth + 1;
        call Rec(n - 1);
      end if;
  r2: bump(n);
      return;
end procedure;

begin
  top: call Rec(2);
  fin: assert ~Calling /\ x = 0;
end algorithm; *)
====
