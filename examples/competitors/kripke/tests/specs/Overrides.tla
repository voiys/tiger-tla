------------------------------ MODULE Overrides ------------------------------
\* The CommunityModules operators TLC implements in Java, which kripke
\* implements natively: each value as TLC 2026.02.28 gives it with
\* CommunityModules' overrides (the folds take TLC's order of a set or a
\* domain, kSubset lists its subsets in its override's order).
EXTENDS Integers, Sequences, FiniteSets, TLC, SequencesExt, FiniteSetsExt,
        Functions, Bitwise, Combinatorics, DyadicRationals, Statistics,
        IOUtils, Json

Pair(a, b) == <<a, b>>

ASSUME SetToSeq({3, 1, 2}) = <<1, 2, 3>> /\ SetToSeqs({1, 2}) = {<<1, 2>>, <<2, 1>>}
ASSUME AllSubSeqs(<<1, 2, 3>>)
         = {<<>>, <<1>>, <<2>>, <<3>>, <<1, 2>>, <<1, 3>>, <<2, 3>>, <<1, 2, 3>>}
ASSUME FoldSeq(Pair, 0, <<1, 2, 3>>) = <<3, <<2, <<1, 0>>>>>>
ASSUME FoldLeft(Pair, 0, <<1, 2, 3>>) = <<<<<<0, 1>>, 2>>, 3>>
ASSUME FoldRight(Pair, <<1, 2, 3>>, 0) = <<1, <<2, <<3, 0>>>>>>
ASSUME FoldLeftDomain(Pair, 0, <<"a", "b">>) = <<<<0, 1>>, 2>>
ASSUME FoldRightDomain(Pair, <<"a", "b">>, 0) = <<1, <<2, 0>>>>
ASSUME FoldSet(Pair, 0, {1, 2, 3}) = <<3, <<2, <<1, 0>>>>>>
ASSUME FoldFunction(Pair, 0, <<1, 2, 3>>) = <<3, <<2, <<1, 0>>>>>>
ASSUME FoldFunctionOnSet(Pair, 0, <<1, 2, 3>>, {1, 3}) = <<3, <<1, 0>>>>
ASSUME FoldSet(+, 0, {1, 2, 3}) = 6 /\ FoldFunctionOnSet(+, 0, <<1, 2, 3>>, {1, 3}) = 4
ASSUME Contains(<<1, 2>>, 2) /\ ~Contains(<<1, 2>>, 3)
ASSUME IsPrefix(<<1>>, <<1, 2>>) /\ ~IsPrefix(<<2>>, <<1, 2>>) /\ IsPrefix("ab", "abc")
ASSUME LongestCommonPrefix({<<1, 2, 3>>, <<1, 2, 4>>}) = <<1, 2>>
ASSUME LongestCommonPrefix({"abc", "abd"}) = "ab"
ASSUME RemoveFirst(<<1, 2, 1>>, 1) = <<2, 1>>
ASSUME RemoveFirstMatch(<<1, 2, 3, 4>>, LAMBDA e : e > 2) = <<1, 2, 4>>
ASSUME SelectInSeq(<<1, 2, 3, 4>>, LAMBDA e : e > 2) = 3
ASSUME SelectLastInSeq(<<1, 2, 3, 4>>, LAMBDA e : e > 2) = 4
ASSUME SelectInSubSeq(<<1, 2, 3, 4, 5>>, 2, 4, LAMBDA e : e > 1) = 2
ASSUME SelectLastInSubSeq(<<1, 2, 3, 4, 5>>, 2, 4, LAMBDA e : e > 1) = 4
ASSUME SelectInSubSeq(<<1, 2, 3>>, 2, 0, LAMBDA e : TRUE) = 0
ASSUME Suffixes(<<1, 2>>) = {<<>>, <<2>>, <<1, 2>>}
ASSUME Quantify(1..10, LAMBDA e : e % 3 = 0) = 3
ASSUME ToString(kSubset(2, 1..4)) = "{{1, 2}, {1, 3}, {2, 3}, {1, 4}, {2, 4}, {3, 4}}"
ASSUME (CHOOSE s \in kSubset(2, 1..4) : s # {1, 2} /\ s # {1, 3}) = {2, 3}
ASSUME kSubset(2, 1..3) = {{1, 2}, {2, 3}, {1, 3}} /\ {1} \notin kSubset(4, 1..3)
ASSUME IsInjective(<<1, 2>>) /\ ~IsInjective(<<1, 1>>)
ASSUME AntiFunction([a |-> 1, b |-> 2]) = <<"a", "b">>
ASSUME <<12 & 10, 12 | 10, 12 ^^ 10, Not(12), Not(-1), shiftR(-8, 1)>>
         = <<8, 14, 6, 3, 0, 2147483644>>
ASSUME choose(30, 15) = 155117520 /\ choose(2, 3) = 0
ASSUME Add([num |-> 1, den |-> 1048576], [num |-> 1, den |-> 1048576])
         = [num |-> 1, den |-> 524288]
ASSUME ChiSquare(<<10, 10>>, <<9, 11>>, "0.05") /\ ~ChiSquare(<<10, 10>>, <<1, 19>>, "0.05")
ASSUME atoi("-17") = -17 /\ atoi("+5") = 5
ASSUME ToJson(<<1, "b", {2, 1}, TRUE>>) = "[1,\"b\",[1,2],true]"
ASSUME ToJsonObject(<<1, 2>>) = "{\"0\":1,\"1\":2}"

VARIABLE x

Init == x = {}
\* Successors in the order of kSubset's override: {2, 3} before {1, 4}.
Next == \E s \in kSubset(2, 1..4) : x' = s
Picked == x \notin {{1, 4}, {2, 3}}
=============================================================================
