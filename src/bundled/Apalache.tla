--------------------------- MODULE Apalache -----------------------------------
(*
 * Standard operators for Apalache and Quint-compiled TLA+ specifications.
 * Compatible with TLC, Apalache, and tiger-tla (native overrides in apalache_ops.zig).
 *)
LOCAL INSTANCE Integers
LOCAL INSTANCE Sequences

\* @type: (a, a) => Bool;
__x := __e == __x = __e

\* @type: Int => a;
Gen(__size) == {}

\* @type: Set(a) => a;
Guess(__S) == CHOOSE __x \in __S : TRUE

\* @type: Set(<<a, b>>) => (a -> b);
SetAsFun(__S) ==
    LET __Dom == { __x : <<__x, __y>> \in __S }
        __Rng == { __y : <<__x, __y>> \in __S }
    IN
    [ __x \in __Dom |-> CHOOSE __y \in __Rng : <<__x, __y>> \in __S ]

\* @type: (Int, Int => a) => Seq(a);
MkSeq(__N, __F(_)) == [ __i \in (1..__N) |-> __F(__i) ]

\* @type: ((Int -> a), Int, Int) => Seq(a);
FunAsSeq(__fn, __len, __capacity) ==
    LET __elem(__i) == __fn[__i] IN
    SubSeq(MkSeq(__capacity, __elem), 1, __len)

\* @type: Bool => Bool;
Skolem(__e) == __e

\* @type: Set(a) => Set(a);
Expand(__S) == __S

\* @type: Bool => Bool;
ConstCardinality(__cardExpr) == __cardExpr

\* @type: ((a, b) => a, a, Set(b)) => a;
RECURSIVE ApaFoldSet(_, _, _)
ApaFoldSet(__Op(_, _), __v, __S) ==
    IF __S = {}
    THEN __v
    ELSE LET __w == CHOOSE __x \in __S : TRUE IN
         LET __T == __S \ {__w} IN
         ApaFoldSet(__Op, __Op(__v, __w), __T)

\* @type: ((a, b) => a, a, Seq(b)) => a;
RECURSIVE ApaFoldSeqLeft(_, _, _)
ApaFoldSeqLeft(__Op(_, _), __v, __seq) ==
    IF __seq = <<>>
    THEN __v
    ELSE ApaFoldSeqLeft(__Op, __Op(__v, Head(__seq)), Tail(__seq))

\* @type: ((a, Int) => a, Int, a) => a;
RECURSIVE Repeat(_, _, _)
Repeat(__F(_, _), __N, __x) ==
    IF __N <= 0
    THEN __x
    ELSE __F(Repeat(__F, __N - 1, __x), __N)

===============================================================================
