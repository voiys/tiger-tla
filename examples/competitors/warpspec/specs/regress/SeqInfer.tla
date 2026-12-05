---- MODULE SeqInfer ----
\* A queue that starts empty takes its element type from Next's writes; every sequence up
\* to a length over a set is a sequence type, while other sets of tuples, such as pair's,
\* stay an enum that Len, Head and Tail still read; Range, Head and Tail of a packed
\* sequence, and a read past its length guarded by a length test
EXTENDS Naturals, Sequences, SequencesExt
VARIABLES q, hist, pair
TypeOK == hist \in BoundedSeq({1, 2}, 2) /\ pair \in {<<>>, <<1, 2>>, <<2>>}
Init == q = <<>> /\ hist = <<>> /\ pair = <<>>
Push(x) == /\ Len(q) < 3
           /\ q' = Append(q, <<x, "in">>)
           /\ UNCHANGED <<hist, pair>>
Pop == /\ q /= <<>>
       /\ q' = Tail(q)
       /\ hist' = IF Len(hist) < 2 THEN Append(hist, Len(hist) + 1) ELSE <<>>
       /\ pair' = IF pair = <<>> THEN <<1, 2>> ELSE Tail(pair)
Next == (\E x \in 1..2 : Push(x)) \/ Pop
Inv == /\ \A e \in Range(q) : e[2] = "in"
       /\ Len(q) > 1 => q[2][1] \in 1..2
       /\ q /= <<>> => Head(q)[1] \in {e[1] : e \in Range(q)}
       /\ pair /= <<>> => Head(pair) = 3 - Len(pair)
====
