---- MODULE FieldImportParent ----
EXTENDS FieldImportLeaf
Left(v) == [zzz |-> v, aaa |-> <<v, 0>>]
Right(v) == [zzz |-> v, aaa |-> <<"s", 0>>]
====
