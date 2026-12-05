---- MODULE InitScopes ----
EXTENDS Naturals, TLC
(* --algorithm InitScopes {
   process (Worker \in {1,
          2})
     variables a = {self}, b \in a, c = b;
   { w: skip }
   process (One = 0)
     variables z = 1 = 1, t \in {TRUE, FALSE};
   { o: skip }
} *)
====
