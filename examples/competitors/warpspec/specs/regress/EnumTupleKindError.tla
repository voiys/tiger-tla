---- MODULE EnumTupleKindError ----
\* v comes to hold <<"s">>, which TLC stops on comparing with <<1>>
EXTENDS Naturals
CONSTANT None
VARIABLE v
Init == v = None
Next == v' = <<"s">>
Inv == v = None \/ v # <<1>>
====
