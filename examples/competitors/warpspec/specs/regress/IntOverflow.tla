---------------------------- MODULE IntOverflow ----------------------------
\* TLC's integers are 32-bit, so x * 2^24 is an error once x reaches 128, though
\* x itself stays small
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x < 200 /\ x' = x + 1
Inv == (x * 16777216) \div 16777216 = x
=============================================================================
