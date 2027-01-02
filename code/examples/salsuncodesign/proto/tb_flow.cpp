// tb_flow.cpp: C simulation and RTL simulation of flow_top: parts of the first frame of DATADIR (export_band_stream.m)
// against yref.bin there (flow_ref.cpp)
//
// Copyright (c) 2027, Shogo MURAMATSU
//
// All rights reserved.
//
// Contact address: Shogo MURAMATSU,
//    Faculty of Engineering, Niigata University,
//    8050 2-no-cho Ikarashi, Nishi-ku,
//    Niigata, 950-2181, JAPAN
//
// http://msiplab.eng.niigata-u.ac.jp/
//
#include "band_df.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef GXX_SIM                     // g++ without the library of Vitis HLS: correctly rounded, as the operator
namespace hls { float sqrt(float x) { return std::sqrt(x); } }
#endif
using namespace bdf;
extern "C" void flow_top(hls::burst_maxi<px2_t> src, px2_t *dst, const float *prm, const wraw_t *wmem, const braw_t *bmem, const float *lnmem, int s, int e, int base);
#ifndef DATADIR
#define DATADIR "data"
#endif
template <class T> std::vector<T> rd(const char *n, size_t want)
{
    std::vector<T> v(want); FILE *f = std::fopen((std::string(DATADIR) + "/" + n).c_str(), "rb");
    if (!f || std::fread(v.data(), sizeof(T), want, f) != want) { std::printf("read %s\n", n); std::exit(1); }
    std::fclose(f); return v;
}
static wraw_t wmem[NWORDS]; static braw_t bmem[NBIAS]; static float x[SZY * SZX], y[SZY * SZX], prm[368], ln[2 * NLN];
#ifndef PARTS
#define PARTS {0, NCOLS, 0}
#endif
int main()
{
    auto p = rd<float>("prm.bin", 368), l = rd<float>("ln.bin", 2 * NLN), f = rd<float>("frames.bin", SZY * SZX), g = rd<float>("yref.bin", SZY * SZX);
    const auto w = rd<double>("wmem.bin", NWORDS * PH), b = rd<double>("bmem.bin", NBIAS);
    std::memcpy(prm, p.data(), sizeof prm); std::memcpy(ln, l.data(), sizeof ln); std::memcpy(x, f.data(), sizeof x);
    for (int i = 0; i < NWORDS; i++) { wmem[i] = 0; for (int q = 0; q < PH; q++) wmem[i].range(18 * q + 17, 18 * q) = ap_int<18>((int)w[i * PH + q]); }
    for (int i = 0; i < NBIAS; i++) { const acc_t q = b[i]; ap_int<48> r; r.range(47, 0) = q.range(47, 0); bmem[i] = r; }
    const int parts[][3] = {PARTS}; long bad = 0, n = 0, stray = 0;
    for (const auto &q : parts) {          // 7 columns on both sides of a part must be in the memory of the unit
        const int lo = q[0] > 7 ? q[0] - 7 : 0, hi = q[1] + 7 < NCOLS ? q[1] + 7 : int(NCOLS);
        if (q[2] % NB || q[2] > lo || hi > q[2] + LW) { std::printf("bad part %d-%d from %d\n", q[0], q[1], q[2]); return 2; }
    }
    for (const auto &q : parts) {
        for (float &v : y) v = 99.f;
        flow_top(reinterpret_cast<px2_t *>(x), reinterpret_cast<px2_t *>(y), prm, wmem, bmem, ln, q[0], q[1], q[2]);
        for (int r = 0; r < SZY; r++) for (int c = 0; c < SZX; c++) {
            const float v = y[r * SZX + c];
            if (c >= q[0] * MX && c < q[1] * MX) { n++; bad += v != g[r * SZX + c]; } else stray += v != 99.f;
        }
        if (std::getenv("OUT")) { FILE *o = std::fopen(std::getenv("OUT"), "wb"); std::fwrite(y, 4, SZY * SZX, o); std::fclose(o); }
        std::printf("part %d-%d from %d: %ld pixels so far, %ld differ, %ld written outside\n", q[0], q[1], q[2], n, bad, stray);
    }
    std::printf("%s\n", bad + stray ? "FAIL" : "ALL EQUAL");
    return bad + stray ? 1 : 0;
}
