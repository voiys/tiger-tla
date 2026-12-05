---- MODULE JavaBuiltins ----
\* Operators TLC implements in Java, evaluated on constants when the model is generated: each
\* ASSUME holds under TLC with CommunityModules-deps.jar, and the behavior's counts depend on
\* the values ToString, SortSeq, SetToSeq and Permutations give
EXTENDS Integers, Sequences, FiniteSets, TLC, SequencesExt, Json, IOUtils
VARIABLE s

Words == SortSeq(<<3, 1, 2, 1>>, LAMBDA a, b : a < b)
Order == SetToSeq({30, 10, 20})
Big == Permutations(1 .. 9)
Draw == RandomElement(SUBSET (1 .. 12))

ASSUME ToString(<<1, "a\"b", {2, 1}, [a |-> FALSE, b |-> TRUE], <<>>, -5>>)
         = "<<1, \"a\\\"b\", {1, 2}, [a |-> FALSE, b |-> TRUE], <<>>, -5>>"
ASSUME ToString([{1, 2} -> {3}]) = "{<<3, 3>>}"
ASSUME ToString((2 :> "x" @@ 3 :> "y")) = "(2 :> \"x\" @@ 3 :> \"y\")"
ASSUME Words = <<1, 1, 2, 3>>
ASSUME SortSeq(<<<<1, "a">>, <<0, "b">>, <<1, "c">>>>, LAMBDA a, b : a[1] <= b[1])
         = <<<<0, "b">>, <<1, "c">>, <<1, "a">>>>
ASSUME Order = <<10, 20, 30>>
ASSUME Cardinality(Big) = 362880 /\ <<2, 1, 3, 4, 5, 6, 7, 8, 9>> \in Big
         /\ <<1, 1, 3, 4, 5, 6, 7, 8, 9>> \notin Big
ASSUME Draw \subseteq 1 .. 12 /\ Draw = Draw
ASSUME RandomElement([{1, 2} -> {3, 4}]) \in [{1, 2} -> {3, 4}]
ASSUME ToJson([n |-> 3, r |-> {2, 1}, t |-> <<"a", FALSE>>]) = "{\"n\":3,\"r\":[1,2],\"t\":[\"a\",false]}"
ASSUME ToJsonObject(<<5, 6>>) = "{\"0\":5,\"1\":6}"
ASSUME atoi("-42") = -42
ASSUME \A k \in DOMAIN IOEnv : IOEnv[k] \in STRING
ASSUME TLCGet("config").mode = "bfs" /\ TLCGet("level") = 0
ASSUME TLCSet(3, 7) /\ TLCGet(3) = 7 /\ TLCEval(TLCGet(3) + 1) = 8
ASSUME "ab" \o "cd" = "abcd"
ASSUME PrintT(<<"JavaBuiltins", Words>>)

Init == s = Order
Next == \E i \in 1 .. Len(s), j \in 1 .. Len(s) :
          s' = [s EXCEPT ![i] = s[j], ![j] = s[i]]
Inv == /\ Len(s) = 3
       /\ {s[k] : k \in 1 .. 3} = {10, 20, 30}
       /\ s \in {SetToSeq({10, 20, 30})} \/ s[1] # 10 \/ s[2] # 20
====
