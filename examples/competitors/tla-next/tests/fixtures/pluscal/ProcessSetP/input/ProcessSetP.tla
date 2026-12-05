---- MODULE ProcessSetP ----
EXTENDS Naturals, Sequences, TLC
CONSTANT N

(*
--algorithm ProcessSetP
variables turn = 1, count = 0;
process Worker \in 1..N
variables local = 0, pick \in {1, 2};
begin
  w1: await turn = self;
      local := count;
  w2: count := local + pick;
      turn := (self % N) + 1;
end process
end algorithm
*)

====
