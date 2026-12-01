#pragma once
#include <stitch.h>
#include <tiger_tla.h>
#include <cstring>
#include <ostream>
#include <string>
#include <vector>

struct SpecPair {
    std::string tla;
    std::string cfg;
};

inline std::ostream& operator<<(std::ostream& o, const SpecPair& s) {
    auto nl = s.tla.find('\n');
    return o << s.tla.substr(0, nl == std::string::npos ? 40 : nl)
             << " (tla=" << s.tla.size() << "B, cfg=" << s.cfg.size() << "B)";
}

STITCH_DATATYPE(TlaText);
STITCH_DATATYPE(CfgText);
STITCH_DATATYPE(ValidSpec);

STITCH_OBJECT(SpecHandle, SpecPair*);
STITCH_DROP(SpecHandle, [](SpecPair* s) { delete s; });

namespace tiger_stitch {

inline std::string build_structured_tla(stitch::Source& s, std::string& out_cfg) {
    int n_vars = (int)s.range(1, 4);
    int kind[4];
    int hi[4];
    for (int i = 0; i < n_vars; i++) {
        kind[i] = (int)s.choice(4); // 0=int, 1=bool, 2=enum, 3=subset
        hi[i] = (kind[i] == 1) ? 1 : (int)s.range(1, 3);
    }

    std::string tla = "---- MODULE StitchFuzz ----\nEXTENDS Integers, FiniteSets\nVARIABLES ";
    for (int i = 0; i < n_vars; i++) {
        if (i > 0) tla += ", ";
        tla += "v" + std::to_string(i);
    }
    tla += "\n";

    tla += "Init ==\n";
    for (int i = 0; i < n_vars; i++) {
        tla += "  /\\ v" + std::to_string(i);
        bool nondet = s.coin(0.35);
        if (kind[i] == 0) {
            if (nondet) tla += " \\in 0.." + std::to_string(hi[i]) + "\n";
            else tla += " = 0\n";
        } else if (kind[i] == 1) {
            tla += nondet ? " \\in BOOLEAN\n" : " = FALSE\n";
        } else if (kind[i] == 2) {
            if (nondet) tla += " \\in {\"a\", \"b\"}\n";
            else tla += " = \"a\"\n";
        } else {
            if (nondet) tla += " \\subseteq {1, 2}\n";
            else tla += " = {}\n";
        }
    }

    int n_acts = (int)s.range(1, 3);
    for (int a = 0; a < n_acts; a++) {
        tla += "Act" + std::to_string(a) + " ==\n";
        int target = (int)s.choice(n_vars);
        for (int i = 0; i < n_vars; i++) {
            tla += "  /\\ ";
            if (i != target) {
                tla += "v" + std::to_string(i) + "' = v" + std::to_string(i) + "\n";
                continue;
            }
            if (kind[i] == 0) {
                if (s.coin(0.5)) {
                    tla += "v" + std::to_string(i) + " < " + std::to_string(hi[i]) +
                           " /\\ v" + std::to_string(i) + "' = v" + std::to_string(i) + " + 1\n";
                } else {
                    tla += "v" + std::to_string(i) + " > 0 /\\ v" + std::to_string(i) +
                           "' = v" + std::to_string(i) + " - 1\n";
                }
            } else if (kind[i] == 1) {
                tla += "v" + std::to_string(i) + "' = ~v" + std::to_string(i) + "\n";
            } else if (kind[i] == 2) {
                tla += "v" + std::to_string(i) + " = \"a\" /\\ v" + std::to_string(i) +
                       "' = \"b\"\n";
            } else {
                int elem = (int)s.range(1, 2);
                if (s.coin(0.5)) {
                    tla += std::to_string(elem) + " \\notin v" + std::to_string(i) +
                           " /\\ v" + std::to_string(i) + "' = v" + std::to_string(i) +
                           " \\cup {" + std::to_string(elem) + "}\n";
                } else {
                    tla += std::to_string(elem) + " \\in v" + std::to_string(i) +
                           " /\\ v" + std::to_string(i) + "' = v" + std::to_string(i) +
                           " \\ {" + std::to_string(elem) + "}\n";
                }
            }
        }
    }

    tla += "Next == Act0";
    for (int a = 1; a < n_acts; a++) tla += " \\/ Act" + std::to_string(a);
    tla += "\n";

    tla += "TypeOK ==\n";
    for (int i = 0; i < n_vars; i++) {
        tla += "  /\\ v" + std::to_string(i);
        if (kind[i] == 0) tla += " \\in 0.." + std::to_string(hi[i]) + "\n";
        else if (kind[i] == 1) tla += " \\in BOOLEAN\n";
        else if (kind[i] == 2) tla += " \\in {\"a\", \"b\"}\n";
        else tla += " \\subseteq {1, 2}\n";
    }

    tla += "Safety == v0 = v0\n";
    if (s.coin(0.25)) {
        tla += "BugInv == ";
        if (kind[0] == 0) tla += "v0 < " + std::to_string(hi[0]) + "\n";
        else if (kind[0] == 1) tla += "~v0\n";
        else if (kind[0] == 2) tla += "v0 # \"b\"\n";
        else tla += "Cardinality(v0) < 2\n";
    }
    if (s.coin(0.3)) {
        tla += "Bound == ";
        if (kind[0] == 0) tla += "v0 <= " + std::to_string(hi[0]) + "\n";
        else if (kind[0] == 1) tla += "v0 \\in BOOLEAN\n";
        else if (kind[0] == 2) tla += "v0 \\in {\"a\", \"b\"}\n";
        else tla += "Cardinality(v0) <= 1\n";
    }
    tla += "====\n";

    out_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Safety\n";
    if (tla.find("BugInv ==") != std::string::npos) out_cfg += "INVARIANT BugInv\n";
    if (tla.find("Bound ==") != std::string::npos) out_cfg += "CONSTRAINT Bound\n";
    if (s.coin(0.8)) out_cfg += "CHECK_DEADLOCK FALSE\n";
    return tla;
}

} // namespace tiger_stitch

STITCH_DECODER(ValidSpec, [](stitch::Source& s) {
    SpecPair sp;
    sp.tla = tiger_stitch::build_structured_tla(s, sp.cfg);
    return sp;
});
