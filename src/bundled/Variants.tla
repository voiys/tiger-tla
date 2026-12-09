------------------------------- MODULE Variants -------------------------------
(*
 * Tagged variant operators compatible with Apalache Snowcat TS 1.2 and Quint.
 * Native overrides live in apalache_ops.zig.
 *)

\* @type: UNIT;
UNIT == "U_OF_UNIT"

\* @type: (Str, a) => Variant(b);
Variant(__tagName, __value) ==
    [ __t \in { __tagName } |-> __value ]

\* @type: (Str, Set(Variant(b))) => Set(a);
VariantFilter(__tagName, __S) ==
    { __f[__tagName] : __f \in { __e \in __S : __tagName \in DOMAIN __e } }

\* @type: Variant(b) => Str;
VariantTag(__variant) ==
    CHOOSE __tag \in DOMAIN __variant : TRUE

\* @type: (Str, Variant(b), a) => a;
VariantGetOrElse(__tagName, __variant, __defaultValue) ==
    IF __tagName \in DOMAIN __variant
    THEN __variant[__tagName]
    ELSE __defaultValue

\* @type: (Str, Variant(b)) => a;
VariantGetUnsafe(__tagName, __variant) ==
    __variant[__tagName]

===============================================================================
