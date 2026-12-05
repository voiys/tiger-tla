---- MODULE Selectors ----
\* Subexpression selectors as TLC evaluates them: numbered operands, !<< and !>>, !:,
\* quantifier bodies by !@ and !(args), labels with and without parameters, LET definitions,
\* CASE arms, record fields, function and binder ranges, through parentheses and labels,
\* through an INSTANCE with substitutions, from an extended module, inside a LET, and as an
\* operator argument. Every invariant holds: 5 distinct states, 11 generated, depth 3
EXTENDS SelectorsBase
M == INSTANCE SelectorsM WITH K <- 2, y <- x + 1
ASSUME Asm == 1 + 1 = 2
Init == x = 0
Step(d) == x' = (x + d) % 5
Next == \E d \in {1, 2} : Step(d)
Q == \A k \in 0..4 : k + x >= x + 2
E == \E k \in 0..4 : k = x + 1
Lbl == /\ x >= 0
       /\ lab :: x < 5
       /\ \A y \in 0..2 : mid(y) :: y + x >= y
Ar == x + 3
Use(F(_), v) == F(v)
R == [a |-> x, b |-> x + 1]
C == CASE x = 0 -> 10 [] x = 1 -> 20 [] OTHER -> 30
F == [i \in 1..3 |-> i + x]
App == F[1]
Pair == <<x, x + 1>>
Lt == LET u == x + 1 IN lab2 :: u * 2
Ch == CHOOSE v \in 0..9 : v = x
Fil == {v \in 0..9 : v < x}
Map == {v + 1 : v \in 0..2}
Nest == \A p \in 0..1 : \E q \in 0..1 : p + q >= 0
Par == (x + 1) * 2
Fd[i \in 1..2] == i + x
Ex == [F EXCEPT ![1] = 0]
Ld == LET W(z) == wl :: z + x IN W(1)
Inv1 == Q!(2)
Inv2 == Use(Q!@, 3)
Inv3 == Q!1 = 0..4
Inv4 == Lbl!lab
Inv5 == Lbl!mid(7)
Inv6 == Ar!<< = x /\ Ar!>> = 3
Inv7 == Lbl!2 /\ Lbl!2!<< = x /\ Lbl!2!>> = 5
Inv8 == \A k \in 0..4 : E!(k) = (k = x + 1)
Inv9 == Ar!: = x + 3
Inv10 == Lbl!3!(1) /\ Lbl!3!1 = 0..2
Inv11 == Lbl!lab!<< = x
Inv12 == Step(1)!>>!<<!<< = x /\ Step(2)!>>!>> = 5
Inst1 == M!P(3)!lab = (x + 1 + 3 > 2)
Inst2 == M!P(3)!inner(2) = (2 * (x + 1) = 3)
Inst3 == M!L!:!G(5) = 5 + (x + 1) * 2
Inst4 == M!L!:!t = (x + 1) * 2 /\ M!L!1 = M!L
Inst5 == Use(M!P!lab, 3) = (x + 1 + 3 > 2)
Ext == Base!blab /\ Base!1 /\ Base!2!<< = x
Rec == R!1 = x /\ R!2 = x + 1 /\ Ex!1 = F
Case == C!1!1 = (x = 0) /\ C!2!2 = 20 /\ C!3!2 = 30
Fun == F!1 = 1..3 /\ F!(2) = 2 + x /\ App!1 = F /\ App!2 = 1
Fdef == Fd!(1) = 1 + x /\ Fd!1 = 1..2
Tup == Pair!2 = x + 1 /\ Pair!<< = x /\ Par!<<!>> = 1
Lets == Lt!lab2 = (x + 1) * 2 /\ Ld!:!W(4)!wl = 4 + x
LetDef == LET H == /\ x >= 0
                   /\ x < 9
          IN  H!2 /\ H!1
Binders == /\ Ch!(x) /\ Ch!1 = 0..9
           /\ Fil!(1) = (1 < x)
           /\ Map!(3) = 4 /\ Map!1 = 0..2
           /\ Nest!(1)!(0) /\ Nest!(1)!1 = 0..1
Assumed == Asm!<< = 2 /\ x >= 0
====
