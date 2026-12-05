------------------------------ MODULE BagFolds ------------------------------
\* BagsExt's FoldBag as TLC's Java override computes it: acc := op(acc, e)
\* for each copy of each element e of the bag's domain, in TLC's order. Its
\* definition folds otherwise and fails on From below. TLC 2026.11.28 with
\* CommunityModules gives these values; with TLC 2026.02.28 the override
\* fails, as it wants a newer TLC.
EXTENDS Naturals, Sequences, Bags, BagsExt

VARIABLE msgs

Msg(i, k) == [src |-> i, seq |-> k]

\* The messages from node i, as etcd-io/raft's PendingMessages takes them:
\* the element is the operator's second argument.
From(i) == FoldBag(LAMBDA acc, m : IF m.src = i THEN acc (+) SetToBag({m}) ELSE acc,
                   EmptyBag, msgs)

Init == msgs = EmptyBag
Next == \E i \in {1, 2}, k \in {1, 2} :
          /\ BagCardinality(msgs) < 3
          /\ msgs' = msgs (+) SetToBag({Msg(i, k)})
Spec == Init /\ [][Next]_msgs

Split == From(1) (+) From(2) = msgs

ASSUME FoldBag(LAMBDA acc, e : acc \o <<e>>, <<>>, <<3, 1>>) = <<1, 1, 1, 2>>
ASSUME FoldBag(LAMBDA acc, e : acc + e, 0, SetToBag({1, 2}) (+) SetToBag({2})) = 5
ASSUME FoldBag(LAMBDA acc, e : acc + e, 7, EmptyBag) = 7
=============================================================================
