---- MODULE FieldImport ----
\* TLC interns a module's names before those of the modules it extends, so the field name
\* this module's parent spells first, zzz, comes first though the leaf spells aaa: zzz
\* differs (0 against 1) before TLC reaches aaa, which it cannot compare
EXTENDS FieldImportParent
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == Left(x) # Right(1)
====
