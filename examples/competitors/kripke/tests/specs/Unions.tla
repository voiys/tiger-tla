---------------------------- MODULE Unions ----------------------------
(* Unions, intersections and differences of listed sets, printed in a
   counterexample in TLC's order. *)
EXTENDS Naturals
CONSTANTS m1, m2, m3
VARIABLE s

Init == s = [a |-> {3, 1} \cup {4, 2, 1},
             b |-> {"y", "x"} \cup {"z", "x"},
             c |-> {{1}, {2, 3}} \cup {{0}, {1}, {}},
             d |-> {<<2, 1>>, <<1, 2>>} \cap {<<1, 2>>, <<3, 3>>},
             e |-> (1 .. 5) \ {2, 4},
             f |-> {m3, m1} \cup {m2, m3},
             g |-> {} \cup {[x |-> 1], [x |-> 0]},
             h |-> {1, 2} \cup (3 .. 4)]

Next == s' = [s EXCEPT !.a = s.a \cup {0}]

Small == s.a # {0, 1, 2, 3, 4}
Mixed == s.a \cup {"a"} # {}
=============================================================================
