----------------------------- MODULE StringReplace -----------------------------
\* SequencesExt's ReplaceFirstSubSeq(r, s, t) and ReplaceAllSubSeqs(r, s, t)
\* of three strings, as TLC's overrides compute them: s in t replaced by r,
\* the first occurrence or every one from the left; an empty s puts r
\* before t, or before each of t's characters.
EXTENDS Naturals, Sequences, SequencesExt

ASSUME ReplaceAllSubSeqs("dd", "d", "dd") = "dddd"
ASSUME ReplaceAllSubSeqs("x", "", "abc") = "xaxbxc"
ASSUME ReplaceAllSubSeqs("x", "", "") = "x"
ASSUME ReplaceAllSubSeqs("b", "aa", "aaaaa") = "bba"
ASSUME ReplaceFirstSubSeq("X", "a", "banana") = "bXnana"
ASSUME ReplaceFirstSubSeq("X", "", "ab") = "Xab"
ASSUME ReplaceFirstSubSeq("X", "q", "ab") = "ab"

VARIABLE x
Init == x = 0
Next == UNCHANGED x
=============================================================================
