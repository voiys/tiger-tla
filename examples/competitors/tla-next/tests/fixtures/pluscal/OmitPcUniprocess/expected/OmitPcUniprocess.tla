---- MODULE OmitPcUniprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm OmitPcUniprocess
variables x = 0;
begin
  loop: while TRUE do
          x := (x + 1) % 3;
        end while;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "ded2660d" /\ chksum(tla) = "e721c737")
VARIABLE x

vars == << x >>

Init == (* Global variables *)
        /\ x = 0

Next == x' = (x + 1) % 3

Spec == Init /\ [][Next]_vars

\* END TRANSLATION 

====
