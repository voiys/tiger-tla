----------------------------- MODULE ActionForms -----------------------------
\* Forms of an action and of its parts the other models leave out: `P => A`
\* as an action, with P true and with P false; an action passed as an
\* argument; `UNCHANGED` of a variable that already has its next value; a
\* quantifier over two sets of which one is empty; a declared constant the
\* configuration replaces by a definition, and a boolean one; `EXCEPT` with
\* two updates, a `LET` as an operand, and unary minus of an expression.
EXTENDS Integers

CONSTANTS Flag, Limit
VARIABLES x, f

Bound == 3
Do(A) == A

Init == x = 0 /\ f = [i \in 0..1 |-> 0]

Step ==
    /\ Flag => x' = (x + 1) % Limit
    /\ ~Flag => x' = 7
    /\ Do(f' = [f EXCEPT ![0] = x, ![1] = (LET d == x + 1 IN d) % Limit])
    /\ UNCHANGED <<x>> \/ x' # x

Back ==
    /\ x' = -(0 - x) % Limit
    /\ UNCHANGED x
    /\ UNCHANGED f

Never == \E a \in {}, b \in {1, 2} : x' = a + b /\ UNCHANGED f

Next == Step \/ Back \/ Never

Small == x < Limit /\ f[0] < Limit
=============================================================================
