------------------------------ MODULE VariantMsgs ------------------------------
\* a channel of token and basic messages, records with different fields; with
\* Bad, a white token at -1 among three messages violates Inv
EXTENDS Integers, Sequences
CONSTANT Bad
VARIABLES box, sent
Tok == [type : {"tok"}, q : Int, color : {"white", "black"}]
Pl == [type : {"pl"}]
Msg == Tok \cup Pl
TypeOK == box \in Seq(Msg) /\ sent \in 0..3
Init == /\ box = <<[type |-> "tok", q |-> 0, color |-> "white"]>>
        /\ sent = 0
Send == /\ sent < 3
        /\ box' = Append(box, IF sent % 2 = 0
                              THEN [type |-> "pl"]
                              ELSE [type |-> "tok", q |-> sent, color |-> "black"])
        /\ sent' = sent + 1
\* the first message leaves; a token comes back with its count lowered
Recv == /\ box /= <<>>
        /\ LET m == Head(box)
           IN box' = IF m.type = "tok" /\ m["q"] > -2
                     THEN Append(Tail(box), [m EXCEPT !.q = @ - 1, !.color = "white"])
                     ELSE Tail(box)
        /\ UNCHANGED sent
Next == Send \/ Recv
Inv == Bad => Len(box) < 3 \/ \A k \in 1..Len(box) : box[k] /= [type |-> "tok", q |-> -1, color |-> "white"]
==============================================================================
