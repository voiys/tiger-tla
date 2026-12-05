---- MODULE StdModules ----
EXTENDS Naturals, Integers, Sequences, FiniteSets, Bags, TLC

VARIABLE done

IsEven(n) == n % 2 = 0
Lt(a, b) == a < b

ArithOK ==
  /\ 2 + 3 = 5
  /\ 10 - 3 = 7
  /\ 3 * 4 = 12
  /\ 7 \div 2 = 3
  /\ 7 % 3 = 1
  /\ 2 ^ 4 = 16
  /\ (-5) + 8 = 3
  /\ 1..3 = {1, 2, 3}

SeqOK ==
  LET s == <<3, 1, 2, 4>>
  IN /\ Len(s) = 4
     /\ Head(s) = 3
     /\ Tail(s) = <<1, 2, 4>>
     /\ Append(<<1, 2>>, 3) = <<1, 2, 3>>
     /\ (<<1, 2>> \o <<3, 4>>) = <<1, 2, 3, 4>>
     /\ SubSeq(s, 2, 3) = <<1, 2>>
     /\ SelectSeq(s, IsEven) = <<2, 4>>
     /\ SortSeq(s, Lt) = <<1, 2, 3, 4>>

SetFnOK ==
  LET S == {1, 2, 3}
      f == [x \in S |-> x * 2]
      g == [f EXCEPT ![2] = @ + 10]
      h == (1 :> "a") @@ (2 :> "b")
      r == [k |-> 1, v |-> "ok"]
  IN /\ IsFiniteSet(S)
     /\ Cardinality(S) = 3
     /\ Cardinality(SUBSET {1, 2}) = 4
     /\ UNION {{1}, {2, 3}} = {1, 2, 3}
     /\ {x \in 1..5 : x > 3} = {4, 5}
     /\ {x * 2 : x \in {1, 2}} = {2, 4}
     /\ DOMAIN f = S
     /\ g[2] = 14
     /\ h[1] = "a" /\ h[2] = "b"
     /\ r.v = "ok"
     /\ (CHOOSE x \in S : x > 2) = 3
     /\ (CASE 1 = 2 -> "no" [] 2 = 2 -> "yes" [] OTHER -> "other") = "yes"

BagOK ==
  LET b1 == SetToBag({1, 2})
      b2 == b1 (+) SetToBag({2, 3})
  IN /\ IsABag(b2)
     /\ BagIn(2, b2)
     /\ CopiesIn(2, b2) = 2
     /\ BagCardinality(b2) = 4
     /\ BagToSet(b2) = {1, 2, 3}
     /\ CopiesIn(2, b2 (-) b1) = 1

Init == done = FALSE
Next == ~done /\ done' = TRUE

AllOK == ArithOK /\ SeqOK /\ SetFnOK /\ BagOK
====
