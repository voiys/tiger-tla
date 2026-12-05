---- MODULE ProcessLocalShadow ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcessLocalShadow
variables total = 0;
process A \in {1, 2}
variable v = self;
begin
  a1: total := total + v;
  a2: v := total;
end process
process B = 3
variable v = 10;
begin
  b1: total := total + v;
end process
end algorithm
*)

====
