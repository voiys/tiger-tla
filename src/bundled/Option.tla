------------------------------- MODULE Option ---------------------------------
(*
 * Option algebraic datatype operators built on Apalache Variants.
 * Native overrides for core operators live in apalache_ops.zig.
 *)
EXTENDS Apalache, Variants

(* @typeAlias: option = Some(a) | None(UNIT); *)

\* @type: a => $option;
Some(__x) == Variant("Some", __x)

\* @type: () => $option;
None == Variant("None", UNIT)

\* @type: $option => Bool;
IsSome(__o) == VariantTag(__o) = "Some"

\* @type: $option => Bool;
IsNone(__o) == VariantTag(__o) = "None"

\* @type: (Some(a) | None(UNIT), a => b, UNIT => b) => b;
OptionCase(__o, __caseSome(_), __caseNone(_)) ==
    IF IsSome(__o)
    THEN __caseSome(VariantGetUnsafe("Some", __o))
    ELSE __caseNone(UNIT)

\* @type: (a => b, Some(a) | None(UNIT)) => Some(b) | None(UNIT);
OptionMap(__f(_), __o) ==
    LET __caseSome(__x) == Some(__f(__x)) IN
    LET \* @type: UNIT => Some(b) | None(UNIT);
        __caseNone(__u) == None
    IN
    OptionCase(__o, __caseSome, __caseNone)

\* @type: (a => Some(b) | None(UNIT), Some(a) | None(UNIT)) => Some(b) | None(UNIT);
OptionFlatMap(__f(_), __o) ==
    LET __caseSome(__x) == __f(__x) IN
    LET \* @type: UNIT => Some(b) | None(UNIT);
        __caseNone(__u) == None
    IN
    OptionCase(__o, __caseSome, __caseNone)

\* @type: ($option, a) => a;
OptionGetOrElse(__o, __default) ==
    LET __caseSome(__x) == __x IN
    LET __caseNone(__u) == __default IN
    OptionCase(__o, __caseSome, __caseNone)

\* @type: (Some(a) | None(UNIT)) => Seq(a);
OptionToSeq(__o) ==
    LET \* @type: a => Seq(a);
        __caseSome(__x) == <<__x>>
    IN
    LET \* @type: UNIT => Seq(a);
        __caseNone(__u) == <<>>
    IN
    OptionCase(__o, __caseSome, __caseNone)

\* @type: (Some(a) | None(UNIT)) => Set(a);
OptionToSet(__o) ==
    LET \* @type: a => Set(a);
        __caseSome(__x) == {__x}
    IN
    LET \* @type: UNIT => Set(a);
        __caseNone(__u) == {}
    IN
    OptionCase(__o, __caseSome, __caseNone)

\* @type: Set(a) => Some(a) | None(UNIT);
OptionGuess(__s) ==
    LET __getter(__oa, __b) == IF IsSome(__oa) THEN __oa ELSE Some(__b) IN
    ApaFoldSet(__getter, None, __s)

\* @type: (a -> b, Some(a) | None(UNIT)) => Some(b) | None(UNIT);
OptionFunApp(__f, __o) ==
    LET __app(__x) == __f[__x] IN
    OptionMap(__app, __o)

\* @type: (a -> b, Set(a)) => (a -> Some(b) | None(UNIT));
OptionPartialFun(__f, __undefined) ==
    [ __x \in DOMAIN __f \union __undefined |->
        IF __x \in __undefined THEN None ELSE Some(__f[__x]) ]

===============================================================================
