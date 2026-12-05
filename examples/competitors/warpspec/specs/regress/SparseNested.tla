---- MODULE SparseNested ----
\* Sparse sets whose members are sets and variant records: pieces are sets of grid cells
\* from SUBSET of 20 cells, messages are records of two field sets from a universe of
\* 4,803. CHOOSE ... : TRUE takes the least member in TLC's order (sets by size and then
\* by their least differing member, records by field set and then by field values), and
\* UNION, \E and membership range over the members
EXTENDS Naturals, FiniteSets
VARIABLES pieces, msgs
Pos == (0..3) \X (0..4)
Msg == [type : {"a"}, bal : 0..2] \cup
       [type : {"b"}, bal : 0..2, val : SUBSET (1..3), acc : 1..200]
TypeOK == /\ pieces \subseteq SUBSET Pos
          /\ Cardinality(pieces) <= 4
          /\ msgs \subseteq Msg
          /\ Cardinality(msgs) <= 4
Init == /\ pieces = {{<<0, 0>>, <<0, 1>>}, {<<2, 2>>}}
        /\ msgs = {[type |-> "b", bal |-> 1, val |-> {2}, acc |-> 7]}
Place(c) == /\ Cardinality(pieces) < 4
            /\ c \notin UNION pieces
            /\ <<c[1], (c[2] + 1) % 5>> \notin UNION pieces
            /\ pieces' = pieces \cup {{c, <<c[1], (c[2] + 1) % 5>>}}
            /\ UNCHANGED msgs
Take == /\ pieces # {}
        /\ LET p == CHOOSE p \in pieces : TRUE
           IN /\ pieces' = pieces \ {p}
              /\ msgs' = IF Cardinality(msgs) < 3
                           THEN msgs \cup {[type |-> "a", bal |-> Cardinality(p)],
                                           [type |-> "b", bal |-> 2, val |-> {1, 3},
                                            acc |-> (CHOOSE c \in p : TRUE)[1] * 50 + 1]}
                           ELSE msgs
Drop == /\ msgs # {}
        /\ msgs' = msgs \ {CHOOSE m \in msgs : TRUE}
        /\ UNCHANGED pieces
Next == (\E c \in {<<0, 3>>, <<1, 0>>, <<3, 4>>} : Place(c)) \/ Take \/ Drop
Inv == /\ \A p \in pieces : p \subseteq Pos /\ p # {}
       /\ UNION pieces \subseteq Pos
       /\ \A m \in msgs : m.type = "b" => m.val \subseteq 1..3
       /\ (\E m \in msgs : m.type = "a") => (CHOOSE m \in msgs : TRUE).type = "a"
       /\ pieces # {} => Cardinality(CHOOSE p \in pieces : TRUE) <= 2
Short == Cardinality(msgs) < 3
====
