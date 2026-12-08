---- MODULE Labels ----
\* Labels and subexpression selectors (TLA+ version 2), in assumptions, in the next-state relation and in an
\* invariant, through instances included.
EXTENDS Naturals, Sequences
VARIABLES x, y

Ap1(F(_), a) == F(a)
Ap2(F(_, _), a, b) == F(a, b)
Ap3(F(_, _, _), a, b, c) == F(a, b, c)
Ap5(F(_, _, _, _, _), a, b, c, d, e) == F(a, b, c, d, e)

\* ---- positions in each kind of expression ----
Tup == <<11, <<22, 33>>, 44>>
Nest(a) == /\ TRUE
           /\ Len(Tup[a]) > 0
OneItem == /\ Tup[1] = 11
Inner == /\ (/\ 1 = 1 /\ 2 = 3)
         /\ TRUE
Chain == 1 = 1 /\ 2 = 2 /\ 3 = 4
Cond == IF 1 = 2 THEN 5 ELSE 6
Arms == CASE 1 = 2 -> 7 [] 2 = 2 -> 8 [] OTHER -> 9
Rcd == [a |-> 1, b |-> <<2, 3>>]
RcdSet == [a : {1}, b : {2, 3}]
Exc == [Rcd EXCEPT !.a = 5]
Fld == Rcd.b
Prod == {1} \X {2} \X {3}
Fcn == [i \in 1..3, j \in {7} |-> i + j]
Filter == {i \in 1..5 : i > 3}
Map == {<<i, j>> : i \in {1}, j \in {2}}
All == \A i \in {1}, <<j, k>> \in {<<2, 3>>} : i + j = k
Unb == \E i, j : i = j
Some == CHOOSE i \in {4, 5} : i > 4
Loc == LET Z == 23 IN Z + 1
Opr == LET Twice(a) == a + a IN Twice(3)
Lam == Ap1(LAMBDA a : a + 1, 3)
Whole(a) == a * 2

ASSUME /\ Tup!2 = <<22, 33>> /\ Tup!2!>> = 33
       /\ Nest(2)!2 = TRUE /\ Nest(2)!2!1 = 2 /\ Nest(2)!2!<<!1!>> = 2 /\ Nest(2)!2!1!1!1 = Tup
       /\ OneItem!1 /\ OneItem!1!<<!2 = 1
       /\ Inner!1!1!>>!>> = 3 /\ Inner!1!1!<<
       /\ Chain!2!>> = 4
       /\ Cond!1!>> = 2 /\ Cond!2 = 5 /\ Cond!3 = 6
       /\ Arms!1!1!>> = 2 /\ Arms!2!2 = 8 /\ Arms!3!2 = 9
       /\ Rcd!2!1 = 2 /\ RcdSet!2 = {2, 3} /\ Exc!1 = Rcd /\ Fld!1 = Rcd /\ Fld!2 = "b"
       /\ Prod!3 = {3}
       /\ Fcn!1 = 1..3 /\ Fcn!2 = {7} /\ Fcn!(5, 6) = 11 /\ Ap2(Fcn!@, 5, 6) = 11
       /\ Filter!1 = 1..5 /\ Filter!(9) /\ ~Ap1(Filter!@, 2)
       /\ Map!2 = {2} /\ Map!(8, 9)!<< = 8
       /\ All!2 = {<<2, 3>>} /\ All!(1, 1, 2) /\ ~All!(1, 1, 1) /\ All!(4, 5, 6)!<<!>> = 5
       /\ Unb!(3, 3) /\ ~Ap2(Unb!@, 3, 4)
       /\ Some!1 = {4, 5} /\ ~Some!(3) /\ Some!(3)!<< = 3
       /\ Loc!1 = 24 /\ Loc!1!<< = 23 /\ Loc!:!Z = 23
       /\ Opr!:!Twice(4) = 8 /\ Opr!:!Twice(4)!: = 8 /\ Ap1(Opr!:!Twice, 5) = 10 /\ Opr!:!Twice(4)!<< = 4
       /\ Lam!1!(6) = 7 /\ Ap1(Lam!1!@, 6) = 7
       /\ Whole(4)!: = 8 /\ Whole(4)!<< = 4 /\ Ap1(Whole!<<, 9) = 9

\* ---- labels ----
Outer(Arg(_), p) ==
  \A i \in {1, 2}, <<j, k>> \in {<<3, 4>>} :
    row(i, j, k):: LET a ++ b == Arg(a) + b + i + 2 * j + 3 * k
                   IN Arg(1) + p = (sum:: p ++ 5) - (rest:: 12 + i + 2 * j + 3 * k)
Dbl(a) == 2 * a
Pair == a:: b:: <<1, c:: 2>>
Deep(q) == CHOOSE i : top(i):: LET a ++ b == {inner(j):: j + a + b + q : j \in {1}} IN q ++ i

ASSUME /\ Outer(Dbl, 9)
       /\ Outer(Dbl, 9)!row(1, 3, 4)
       /\ Outer(Dbl, 9)!row(1, 3, 4)!sum = 18 + 5 + 1 + 6 + 12
       /\ Outer(Dbl, 9)!row(7, 0, 0)!rest = 19
       /\ Outer(Dbl, 9)!row(1, 3, 4)!:!++(2, 0) = 4 + 0 + 1 + 6 + 12
       /\ Outer(Dbl, 9)!(1, 3, 4)!++(2, 0) = 23
       /\ Outer(Dbl, 9)!(1, 3, 4)!1!>>!>> = 31
       /\ Pair!a = <<1, 2>> /\ Pair!a!b!c = 2 /\ Pair!a!b!2 = 2 /\ Pair!2 = 2
       /\ Deep(1)!top(2) = {5} /\ Deep(1)!top(2)!:!++(3, 4)!inner(5) = 13
       /\ Deep(1)!(2)!++(3, 4)!(5) = 13 /\ Ap5(Deep!top!:!++!@, 1, 2, 3, 4, 5) = 13

\* ---- through instances ----
I == INSTANCE LabelsBase WITH c <- 10
P(n) == INSTANCE LabelsBase WITH c <- n
V == INSTANCE LabelsBase WITH c <- x

ASSUME /\ I!Lim(2)!below(1) /\ I!Lim(2)!below(1)!:!++(1, 1) = 12 /\ I!Lim(2)!1 = 1..2
       /\ P(4)!Sum({1})!(2) = 6 /\ P(4)!Sum({1})!1 = {1} /\ Ap3(P!Sum!@, 4, {}, 2) = 6
       /\ P(4)!Lim(2)!(1)!++(1, 1) = 6 /\ P(4)!Thm!fact /\ I!Thm!fact!>> = 10

\* ---- in actions and invariants ----
Step(v) == /\ lt:: v < 3
           /\ upd:: v' = (inc:: v + 1)
Guard == \E k \in {1, 2} : g(k):: x + k < 6
Pick(S) == CHOOSE e \in S : big(e):: e > 1
Tw == LET D(a) == a + a IN D(x)

Init == x = 0 /\ y = 0
Next == \/ /\ Step(x)!lt
           /\ Step(x)!upd
           /\ y' = Tw!:!D(y) + Step(y)!upd!inc - Step(y)!2!>>!<<
        \/ /\ Guard!g(2)
           /\ x >= 3
           /\ x' = x + Pick({1, 2})!big(1)!<<
           /\ UNCHANGED y
        \/ /\ V!Lim(1)!below(x)!<<!<< = 5 + x
           /\ UNCHANGED <<x, y>>
Inv == /\ Guard!(0)
       /\ Tw!1 = 2 * x
       /\ Pick({x})!1 = {x}
       /\ V!Sum({1})!(y) = x + y
       /\ y <= 7
====
