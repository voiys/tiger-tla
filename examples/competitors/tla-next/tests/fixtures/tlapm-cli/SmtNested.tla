---- MODULE SmtNested ----
EXTENDS TLAPS
THEOREM ASSUME ASSUME ASSUME NEW F(_), F(TRUE)
                      PROVE F(TRUE)
               PROVE FALSE
        PROVE FALSE
BY SMT
====
