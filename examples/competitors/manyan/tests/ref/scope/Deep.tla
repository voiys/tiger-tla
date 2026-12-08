---- MODULE Deep ----
\* A module inside a module inside this one is not seen from here: D is
\* the one inside this module, 3, not 5.
VARIABLE x
---- MODULE Inner ----
---- MODULE M ----
D == 5
====
====
---- MODULE M ----
D == 3
====
I == INSTANCE M
Init == x = I!D
Next == UNCHANGED x
Three == x = 3
====
