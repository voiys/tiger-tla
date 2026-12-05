---- MODULE ErrorFairBeforeVersion15 ----
EXTENDS Naturals

(* --algorithm ErrorFairBeforeVersion15
variables x = 0;
fair begin
  a: while x < 3 do
       x := x + 1;
     end while;
end algorithm; *)
====
