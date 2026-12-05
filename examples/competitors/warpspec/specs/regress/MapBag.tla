---------------------------- MODULE MapBag ----------------------------
\* a bag of messages, a function whose domain is the messages it holds: Init gives bags
\* on different domains, sending adds a key Init never gave and receiving removes one
EXTENDS Integers, Bags
VARIABLES net, sent
Msgs == {"a", "b", "c"}
Init == /\ net \in {EmptyBag, SetToBag({"a"}), SetToBag({"a", "b"})}
        /\ sent = 0
Send(m) == /\ sent < 3
           /\ net' = net (+) SetToBag({m})
           /\ sent' = sent + 1
Recv(m) == /\ net' = net (-) SetToBag({m})
           /\ UNCHANGED sent
Next == \/ \E m \in Msgs : Send(m)
        \/ \E m \in BagToSet(net) : Recv(m)
Inv == /\ BagToSet(net) \subseteq Msgs
       /\ \A m \in DOMAIN net : net[m] > 0 /\ CopiesIn(m, net) = net[m]
       /\ CopiesIn("c", net) <= sent
       /\ BagIn("b", net) => net["b"] <= 4
=============================================================================
