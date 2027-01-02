// flow_ref.cpp: the output that flow_top.cpp must give, for all frames of a folder written by export_band_stream.m:
// band_df.cpp with the whole frame as one band and the atom extension that keeps the coefficients at the boundary
// (LOCAL_EXT). Built by csim_flow.sh.
//
//   flow_ref <dir>     reads size.txt, frames.bin and the parameters, writes yref.bin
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
#include <string>
#include <vector>
#ifdef GXX_SIM                     // g++ without the library of Vitis HLS: correctly rounded, as the operator
namespace hls { float sqrt(float x) { return std::sqrt(x); } }
#endif
using namespace bdf;
static_assert(LOCAL_EXT && TERMINATION && NBANDS == 1, "LOCAL_EXT=1, TERMINATION=1, BAND = SZY / 4");
static std::string dir;
template <class T> std::vector<T> rd(const char *n, size_t want, size_t off = 0)
{
    std::vector<T> v(want); FILE *f = std::fopen((dir + "/" + n).c_str(), "rb");
    if (!f || std::fseek(f, off * sizeof(T), SEEK_SET) || std::fread(v.data(), sizeof(T), want, f) != want) { std::printf("read %s\n", n); std::exit(1); }
    std::fclose(f); return v;
}
static wraw_t wmem[NWORDS]; static braw_t bmem[NBIAS]; static float st[2 * NSTATS], so[2 * NSTATS];
int main(int argc, char **argv)
{
    if (argc != 2) { std::printf("usage: flow_ref <dir>\n"); return 1; }
    dir = argv[1]; const size_t N = (size_t)SZY * SZX; int h = 0, w = 0, n = 0;
    FILE *f = std::fopen((dir + "/size.txt").c_str(), "r");
    if (!f || std::fscanf(f, "%d %d %d", &h, &w, &n) != 3 || h != SZY || w != SZX) { std::printf("size.txt: %d x %d expected\n", int(SZY), int(SZX)); return 1; }
    std::fclose(f);
    auto prm = rd<float>("prm.bin", 368), ln = rd<float>("ln.bin", 2 * NLN); prm.resize(NPRM, 0.f);
    const auto wd = rd<double>("wmem.bin", NWORDS * PH), b = rd<double>("bmem.bin", NBIAS);
    for (int i = 0; i < NWORDS; i++) { wmem[i] = 0; for (int p = 0; p < PH; p++) wmem[i].range(18 * p + 17, 18 * p) = ap_int<18>((int)wd[i * PH + p]); }
    for (int i = 0; i < NBIAS; i++) { const acc_t q = b[i]; ap_int<48> r; r.range(47, 0) = q.range(47, 0); bmem[i] = r; }
    std::vector<float> s(N), d(N), y(N); FILE *o = std::fopen((dir + "/yref.bin").c_str(), "wb");
    if (!o) { std::printf("cannot write yref.bin\n"); return 1; }
    for (int k = 0; k < n; k++) {
        const auto x = rd<float>("frames.bin", N, k * N);
        for (int r = 0; r < SZY; r++) for (int c = 0; c < SZX; c++) s[(size_t)c * SZY + r] = x[(size_t)r * SZX + c];
        salsun2d_band_df(reinterpret_cast<px2_t *>(s.data()), prm.data(), wmem, bmem, ln.data(), st, reinterpret_cast<px2_t *>(d.data()), so, 0, NBANDS);
        for (int r = 0; r < SZY; r++) for (int c = 0; c < SZX; c++) y[(size_t)r * SZX + c] = d[(size_t)c * SZY + r];
        if (std::fwrite(y.data(), 4, N, o) != N) { std::printf("write yref.bin\n"); return 1; }
    }
    return std::fclose(o) != 0;
}
