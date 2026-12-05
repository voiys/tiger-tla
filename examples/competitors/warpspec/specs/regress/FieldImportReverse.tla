---- MODULE FieldImportReverse ----
\* FieldImport with the parent spelling aaa first: TLC compares aaa first and stops on 0
\* against "s"
EXTENDS FieldImportReverseParent
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == Left(x) # Right(1)
====
