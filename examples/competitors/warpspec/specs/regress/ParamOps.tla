---- MODULE ParamOps ----
\* A constant module that ParamInst instantiates with a parameter
EXTENDS Naturals
CONSTANTS k, Cap

Add(y) == IF y + k > Cap THEN Cap ELSE y + k

Within(y) == y <= Cap

RECURSIVE Steps(_)
Steps(y) == IF y >= Cap THEN 0 ELSE 1 + Steps(Add(y))

THEOREM Positive == k > 0
====
