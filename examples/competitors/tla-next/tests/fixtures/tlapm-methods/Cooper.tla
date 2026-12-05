-----------  MODULE Cooper ---------------
EXTENDS Integers

THEOREM SimpleArithmetic == TRUE (*{ by (cooper) }*)

THEOREM ASSUME NEW CONSTANT XXX,
        NEW CONSTANT i \in Int
        PROVE  XXX  \in  Int
BY SimpleArithmetic
====================================
