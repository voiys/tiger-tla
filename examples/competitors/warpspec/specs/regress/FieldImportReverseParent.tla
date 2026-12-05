---- MODULE FieldImportReverseParent ----
EXTENDS FieldImportReverseLeaf
Left(v) == [aaa |-> <<v, 0>>, zzz |-> v]
Right(v) == [aaa |-> <<"s", 0>>, zzz |-> v]
====
