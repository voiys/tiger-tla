---------------------------- MODULE SymMapBag ----------------------------
\* a bag keyed by symmetric model values: SYMMETRY moves each key's domain bit and count to
\* its image's
EXTENDS Integers, Bags, TLC
CONSTANT P
VARIABLE net
Init == net \in {SetToBag({p}) : p \in P}
Send(p) == /\ CopiesIn(p, net) < 2
           /\ net' = net (+) SetToBag({p})
Recv(p) == /\ BagToSet(net) /= {p}
           /\ net' = net (-) SetToBag({p})
Next == \/ \E p \in P : Send(p)
        \/ \E p \in BagToSet(net) : Recv(p)
Inv == /\ BagToSet(net) /= {}
       /\ \A p \in DOMAIN net : net[p] \in 1..2
Perms == Permutations(P)
=============================================================================
