------------------------------ MODULE Wrap ------------------------------
\* Values longer than a line, printed as TLC prints them: in a trace's
\* states, and by Print, both of its arguments.
EXTENDS Naturals, TLC
VARIABLE x, y
Init == x = [alpha |-> 1, beta |-> 2, gamma |-> 3, delta |-> 4, epsilon |-> 5, zeta |-> 6, eta |-> 7, theta |-> 8]
     /\ y = {<<"one", "two", "three">>, <<"four", "five", "six">>, <<"seven", "eight", "nine">>, <<"ten">>}
     /\ Print("hello", TRUE)
Next == x' = [x EXCEPT !.alpha = 100] /\ UNCHANGED y
Inv == x.alpha = 1
=============================================================================
