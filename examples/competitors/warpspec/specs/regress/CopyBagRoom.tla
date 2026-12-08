---- MODULE CopyBagRoom ----
\* dst copies src's bag, whose keys 100 and then 101 lie past the integer room dst's Init
\* keys give: a key src may hold widens dst's as any stored value does, so src's growing by
\* one key is no creep of dst's own keys
EXTENDS Integers, Bags
VARIABLES src, dst
Init == /\ src \in {SetToBag({100}), SetToBag({})}
        /\ dst \in {SetToBag({0}), SetToBag({})}
Next == /\ src' = SetToBag({101})
        /\ dst' = src
====
