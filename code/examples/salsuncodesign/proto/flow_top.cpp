// flow_top.cpp: the SA-LSUN kernel as a flow through the frame (boundary termination only). A part of the frame (LW
// block columns) from top to bottom, one block row after another; the frame is line by line, as from a camera. The
// stages of the analysis and of the synthesis share one estimator and one rotation unit, group by group.
// The rotated blocks return to the memory of the inputs (read_blocks), so the tasks form a cycle. It cannot stop:
// - read_blocks starts a group only if the blocks that it needs are there, and only if all results under way fit
//   into the streams behind it (INFLIGHT), so that rotate can always write, also while read_blocks waits;
// - a started group comes out of the estimator without a next one (est_fl.cpp).
// The output equals that of flow_ref.cpp (the whole frame at once) bit by bit: tb_flow.cpp, host_flow.cpp.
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
#include "band_df.cpp"
#include "est_fl.h"
#ifndef EXTRA
#define EXTRA 1                                       // block rows more between the stages than needed
#endif
#ifndef LW
#define LW 170                                        // block columns of a part with its surroundings
#endif
namespace fl {
using namespace bdf;
constexpr int NGL = LW / NB, NS = NSTAGES + 1;
static_assert(LW % NB == 0, "whole groups");
const int A_[NS] = {1, 2 + EXTRA, 3 + 2 * EXTRA, 4 + 3 * EXTRA, 6 + 4 * EXTRA};
const int Y_[NS] = {7 + 5 * EXTRA, 7 + 5 * EXTRA, 7 + 5 * EXTRA, 6 + 5 * EXTRA, 6 + 5 * EXTRA};
const int AL_[NS] = {-6, -4, -3, -2, -1}, AR_[NS] = {6, 5, 3, 2, 1};
const int YL_[NS] = {0, 0, -1, -1, -1}, YR_[NS] = {0, 1, 1, 1, 1};
constexpr int NT_ = NROWS + 7 + 5 * EXTRA;            // iterations
constexpr int RX = 3 + EXTRA;                         // block rows of the input of a stage
constexpr int NTG = 18;                               // groups rotated in turn: more than the latency of a rotation
constexpr int INFLIGHT = 480, DEEP = 512;             // blocks between read_blocks and its return stream, its depth
typedef ap_fixed<COEF_W + 1, COEF_I + 1> wide_t;
struct hw_t { wide_t v[PS]; };
typedef ap_uint<9> col_t;                             // column of the part, or a group
typedef ap_int<12> lin_t;                             // block row of the frame
struct rng_t { col_t g0, g1; };                       // groups g0..g1-1
struct part_t { ap_int<12> s, e, base; };
struct rngs_t { rng_t an[NS], sy[NS]; };

rng_t rangeOf(part_t p, int lo, int hi)
{
#pragma HLS INLINE
    const ap_int<13> a0 = p.s + lo, b0 = p.e - 1 + hi;
    const ap_int<13> a = a0 > 0 ? a0 : ap_int<13>(0), b = b0 < NCOLS - 1 ? b0 : ap_int<13>(NCOLS - 1);
    rng_t g; g.g0 = ap_uint<10>(a - p.base) / NB; g.g1 = ap_uint<10>(b - p.base) / NB + 1;
    return g;
}
void allRanges(part_t p, rngs_t &r)
{
#pragma HLS INLINE off
    for (int k = 0; k < NS; k++) {
#pragma HLS PIPELINE II = 1
        r.an[k] = rangeOf(p, AL_[k], AR_[k]); r.sy[k] = rangeOf(p, YL_[k], YR_[k]);
    }
}

//---------------------------------------------------------------------------
// DCT: a block row of pixels (MY pixel rows of the part) after another
void dct(hls::burst_maxi<px2_t> src, const float cv[NDEC * NDEC], part_t p, hls::stream<blk_t> &out)
{
    cvh_t cvh[NDEC][NDEC];
#pragma HLS ARRAY_PARTITION variable = cvh type = complete dim = 2
    for (int i = 0; i < NDEC * NDEC; i++) {
#pragma HLS PIPELINE II = 1
        cvh[i % NDEC][i / NDEC] = cvh_t(cv[i]);
    }
    pix_t px[NDEC][LW];                                // pixel iv + ih MY of a block
#pragma HLS ARRAY_PARTITION variable = px type = complete dim = 1
    const int n = (NCOLS - p.base < LW) ? int(NCOLS - p.base) : LW;
lines:
    for (int r = 0; r < NROWS; r++) {
    request:
        for (int iv = 0; iv < MY; iv++) {
#pragma HLS PIPELINE II = 1
            src.read_request(((r * MY + iv) * SZX + p.base * MX) / 2, n * MX / 2);
        }
        ap_uint<2> iv = 0; ap_uint<1> hh = 0; col_t u = 0;
    read:
        for (int i = 0; i < MY * n * MX / 2; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = MY * LW * MX / 2
            const px2_t q = src.read();
            px[iv + (2 * hh) * MY][u] = pix_t(q.v[0]);
            px[iv + (2 * hh + 1) * MY][u] = pix_t(q.v[1]);
            if (hh == 1) { if (u == n - 1) { u = 0; iv++; } else u++; }
            hh = !hh;
        }
        coef_t yv[NDEC];
#pragma HLS ARRAY_PARTITION variable = yv type = complete
        ap_uint<4> k = 0; u = 0;
    transform:
        for (int i = 0; i < n * NDEC / 2; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = LW * NDEC / 2
            for (int h = 0; h < 2; h++) {
                ap_fixed<40, 6> acc = 0;
                for (int j = 0; j < NDEC; j++) acc += cvh[k + h][j] * px[j][u];
                yv[k + h] = coef_rs_t(acc);
            }
            if (k == NDEC - 2) {
                blk_t y; for (int j = 0; j < NDEC; j++) y.v[j] = yv[j];
                out.write(y);
                k = 0; u++;
            } else k += 2;
        }
    }
}

//---------------------------------------------------------------------------
// The groups of the analysis in order, with the last block that each needs: of block row needr up to column needu
struct job_t { ap_uint<3> k; lin_t r; col_t g; lin_t needr; col_t needu, lo, hi; bool last; };
void schedule(part_t p, hls::stream<job_t> &jobs)
{
    rngs_t rg; allRanges(p, rg);
    const int n = (NCOLS - p.base < LW) ? int(NCOLS - p.base) : LW;
iterations:
    for (int t = 0; t < NROWS + 6 + 4 * EXTRA; t++) {
    stages:
        for (int k = 0; k < NS; k++) {
            const int r = t - A_[k];
            if (r < 0 || r >= NROWS) continue;
            // the columns that the input of the stage holds
            const col_t lo = k == 0 ? 0 : int(rg.an[k - 1].g0 * NB), hi = k == 0 ? n - 1 : int(rg.an[k - 1].g1 * NB - 1);
            const col_t g1 = rg.an[k].g1;
        groups:
            for (col_t g = rg.an[k].g0; g < g1; g++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NGL
                job_t j; j.k = k; j.r = r; j.g = g; j.lo = lo; j.hi = hi;
                j.needr = r + 1 < NROWS ? r + 1 : NROWS - 1;
                const col_t nu = g * NB + NB;
                j.needu = nu < hi ? nu : hi;
                j.last = k == NS - 1 && r == NROWS - 1 && g == g1 - 1;
                jobs.write(j);
            }
        }
    }
}

// A block on its way back from the rotations: to the input of stage k (we), and whether a block of the analysis
// left the rotations (done)
struct back_t { half_t l, h; ap_uint<3> k; lin_t r; col_t u; bool we, done; };
struct nbr_t { blk_t y; ap_uint<1> first; bool last; }; // first: stage 0 (15 channels); last: of the last group

// The inputs of all stages, and the blocks of every group from them: for the 9 neighbors the 5 blocks each, zeros
// beyond the frame and for terminated blocks. Never waits for a stream that the blocks on their way back depend on
void read_blocks(hls::stream<job_t> &jobs, hls::stream<blk_t> &dcts, hls::stream<back_t> &back, part_t p,
                 hls::stream<nbr_t> &nbrs, hls::stream<blk_t> &own, hls::stream<estdf_fl::ctag_t> &tags)
{
    static half_t XL[NS * RX * LW], XH[NS * RX * LW];
#pragma HLS AGGREGATE variable = XL
#pragma HLS AGGREGATE variable = XH
#pragma HLS BIND_STORAGE variable = XL type = ram_s2p impl = uram
#pragma HLS BIND_STORAGE variable = XH type = ram_s2p impl = uram
    const int n = (NCOLS - p.base < LW) ? int(NCOLS - p.base) : LW;
    // what the memory holds: the last block written for every stage, seen VIS iterations later (so that no block is
    // read in the cycles of its write)
    constexpr int VIS = 4;
    lin_t dr[NS]; col_t du[NS];
    ap_uint<25> pipe[VIS];
#pragma HLS ARRAY_PARTITION variable = dr type = complete
#pragma HLS ARRAY_PARTITION variable = du type = complete
#pragma HLS ARRAY_PARTITION variable = pipe type = complete
    for (int k = 0; k < NS; k++) {
#pragma HLS UNROLL
        dr[k] = -1; du[k] = 0;
    }
    for (int i = 0; i < VIS; i++) {
#pragma HLS UNROLL
        pipe[i] = 0;
    }
    lin_t xr = 0, cur0 = 0; col_t xu = 0;              // next block of the DCT; block row of stage 0
    bool have = false, ok = false, all = false;
    job_t j = {0, 0, 0, 0, 0, 0, 0, false};
    ap_uint<2> fresh = 0;                              // iterations since the job came, for the flags
    ap_uint<2> iv = 0, ih = 0; ap_uint<3> b = 0;
    ap_uint<10> fly = 0;
    bool room = true, nofly = false, fin = false;
    back_t wb; blk_t wd; bool hb = false, hd = false, dok = false; lin_t dxr = 0; col_t dxu = 0;
    job_t jq = {0, 0, 0, 0, 0, 0, 0, false}; bool hj = false, first = true;   // first: before the first block of a group
cycles:
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 438 * 34 * NT_
#pragma HLS DEPENDENCE variable = XL type = inter direction = RAW distance = 4 true
#pragma HLS DEPENDENCE variable = XH type = inter direction = RAW distance = 4 true
#pragma HLS DEPENDENCE variable = XL type = inter direction = WAR false
#pragma HLS DEPENDENCE variable = XH type = inter direction = WAR false
        // writes: the blocks that return first, else one of the DCT
        // (taken from the streams an iteration before, each on its own: no stream waits for the state of the other)
        bool we = false, done = false; ap_uint<3> wk = 0; lin_t wr = 0; col_t wu = 0; half_t wl, wh;
        const bool hb0 = hb, hd0 = hd;
        if (hb0) {
            we = wb.we; done = wb.done; wk = wb.k; wr = wb.r; wu = wb.u; wl = wb.l; wh = wb.h;
        } else if (hd0) {
            we = true; wr = dxr; wu = dxu;
            for (int i = 0; i < NHALF; i++) { wl.v[i] = wd.v[i]; wh.v[i] = wd.v[NHALF + i]; }
        }
        {
            back_t t; hb = back.read_nb(t); wb = t;
        }
        // (dok: the row of the next DCT block may be written; known an iteration after the row starts)
        bool dnext = xr < NROWS && xr <= cur0 + 2 + EXTRA - 1;
        if (!hd0 || !hb0) {
            blk_t t; bool got = false;
            if (dok) got = dcts.read_nb(t);
            hd = got;
            if (got) {
                wd = t; dxr = xr; dxu = xu;
                if (xu == n - 1) { xu = 0; xr++; dnext = false; } else xu++;
            }
        }
        dok = dnext;
        if (we) {
            const ap_uint<13> a = (wk * RX + ap_uint<12>(wr) % RX) * LW + wu;
            XL[a] = wl; XH[a] = wh;
        }
        const ap_uint<25> q = pipe[VIS - 1];
        for (int i = VIS - 1; i > 0; i--) pipe[i] = pipe[i - 1];
        pipe[0] = (ap_uint<1>(we), wk, ap_uint<12>(wr), ap_uint<9>(wu));
        // reads of the group at hand
        const bool start = ok && first, step = ok || !first;    // (ok, or within a group: have)
        if (start) tags.write((ap_uint<1>(j.last), j.k));
        if (step) {
            const ap_int<11> u = j.g * NB + b - 1 + ih;
            const lin_t r = j.r - 1 + iv;
            const bool off = u < int(j.lo) || u > int(j.hi);   // not in the memory
            const bool none = off || zeroState(j.k, p.base + j.g * NB + b, j.r, iv, ih, 0, NROWS - 1);
            const ap_uint<13> a = off ? ap_uint<13>(0) : ap_uint<13>((j.k * RX + ap_uint<12>(r) % RX) * LW + u);
            const half_t l = XL[a], h = XH[a];
            nbr_t o; blk_t y;
            for (int i = 0; i < NHALF; i++) { y.v[i] = l.v[i]; y.v[NHALF + i] = h.v[i]; }
            if (iv == 1 && ih == 1) own.write(y);
            for (int i = 0; i < NDEC; i++) o.y.v[i] = none ? coef_t(0) : y.v[i];
            o.first = j.k == 0; o.last = j.last && iv == 2 && ih == 2;
            nbrs.write(o);
        }
        fly = fly + (start ? NB : 0) - (done ? 1 : 0);
        // flags for the next iterations, from registers (the blocks that are there only become more)
        const bool there = dr[j.k] > j.needr || (dr[j.k] == j.needr && du[j.k] >= j.needu);
        if (!have) ok = false;
        else if (first && !start) ok = fresh == 3 && there && room;
        if (fresh != 3) fresh++;
        room = fly <= INFLIGHT - 2 * NB;
        if (q[24]) {
            const ap_uint<3> k = q(23, 21);
            dr[k] = ap_int<12>(q(20, 9)); du[k] = q(8, 0);
        }
        const bool hj0 = hj;
        if (!hj0) { job_t t; hj = jobs.read_nb(t); jq = t; }    // the next group, taken early
        if (step) {
            first = false;
            if (b == NB - 1) {
                b = 0;
                if (ih == 2) {
                    ih = 0;
                    if (iv == 2) { iv = 0; have = false; ok = false; first = true; if (j.last) all = true; } else iv++;
                } else ih++;
            } else b++;
        } else if (!have && hj0) {
            j = jq; have = true; hj = false; fresh = 0;
            if (jq.k == 0) cur0 = jq.r;
        }
        go = !fin;
        fin = all && nofly;                            // (after the last group the count only goes down)
        nofly = fly == 0;
    }
}

// The state for the estimator: one channel of the 5 blocks of a neighbor per cycle, the next neighbor read meanwhile.
// Waits for no next neighbor before the rows of this one are out
void serialize(hls::stream<nbr_t> &nbrs, hls::stream<row_t> &features)
{
    blk_t nb[NB], nx[NB];
#pragma HLS ARRAY_PARTITION variable = nb type = complete
#pragma HLS ARRAY_PARTITION variable = nx type = complete
    bool busy = false, full = false, first = false, firstn = false, last = false, lastn = false;
    ap_uint<3> f = 0; ap_uint<4> j = 0;
rows:
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1 style = flp
#pragma HLS LOOP_TRIPCOUNT max = 438 * 34 * NT_
        bool end = false;
        if (busy) {
            row_t o;
            for (int b = 0; b < NB; b++) o.v[b] = toState(nb[b].v[(first ? CH0[0] : CH0[1]) + j]);
            features.write(o);
            end = j == (first ? NCH[0] : NCH[1]) - 1;
            j = end ? ap_uint<4>(0) : ap_uint<4>(j + 1);
            if (end && last) go = false;
        }
        const bool take = full && (!busy || end);
        if (take) {
            for (int b = 0; b < NB; b++) nb[b] = nx[b];
            first = firstn; last = lastn;
        }
        busy = take || (busy && !end);
        nbr_t q;
        if (take) full = false;
        if (!full && nbrs.read_nb(q)) {
            nx[f] = q.y; firstn = q.first; lastn = q.last;
            if (f == NB - 1) { f = 0; full = true; } else f++;
        }
    }
}

//---------------------------------------------------------------------------
// The angles: to words (band_df.h), kept until the synthesis, in the order in which rotate needs them
constexpr int QW = 2 * NQ5;
constexpr int ql(int k) { return (k < 3 ? 7 : 6) + 5 * EXTRA - (k < 4 ? k + 1 + k * EXTRA : 6 + 4 * EXTRA) + 1; }
constexpr int qOff(int k) { return k == 0 ? 0 : qOff(k - 1) + ql(k - 1) * qgWords(k - 1) * NGL; }
constexpr int NQ = qOff(NS);
const int QL_[NS] = {ql(0), ql(1), ql(2), ql(3), ql(4)};
const int QO_[NS] = {qOff(0), qOff(1), qOff(2), qOff(3), qOff(4)};
void angle_words(hls::stream<arow_t> &angles, part_t p, hls::stream<qword_t> &words)
{
    static qword_t Q[NQ];
#pragma HLS BIND_STORAGE variable = Q type = ram_s2p impl = uram latency = 3
    rngs_t rg; allRanges(p, rg);
    ap_uint<5> wp[NS], rp[NS];                         // place of the block row in the memory, analysis and synthesis
#pragma HLS ARRAY_PARTITION variable = wp type = complete
#pragma HLS ARRAY_PARTITION variable = rp type = complete
    for (int k = 0; k < NS; k++) {
#pragma HLS UNROLL
        wp[k] = 0; rp[k] = 0;
    }
iterations:
    for (int t = 0; t < NT_; t++) {
    analysis:
        for (int k = 0; k < NS; k++) {
            const int r = t - A_[k];
            if (r < 0 || r >= NROWS) continue;
            const int nw = qgWords(k), nA = NAK[k];
            int a = QO_[k] + (wp[k] * NGL + rg.an[k].g0) * nw;
        groups:
            for (col_t g = rg.an[k].g0; g < rg.an[k].g1; g++) {
#pragma HLS LOOP_TRIPCOUNT max = NGL
                bool zero[NB];
#pragma HLS ARRAY_PARTITION variable = zero type = complete
                for (int b = 0; b < NB; b++) {
#pragma HLS UNROLL
                    zero[b] = terminated(k, p.base + g * NB + b, r, 0);
                }
                // stage 0 starts with the second word (the first 7 angles are zero)
                if (k == 0) { Q[a] = 0; words.write(0); a++; }
                qword_t acc = 0; ap_uint<3> i = 0;
            rows:
                for (int q = 0; q < nA; q++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 49
                    const arow_t z = angles.read();
                    ap_uint<NQB * NB> row;
                    for (int b = 0; b < NB; b++) row.range(NQB * b + NQB - 1, NQB * b) = zero[b] ? ap_uint<NQB>(0) : encodeAngle(toAngle(z.v[b]), 0);
                    acc = (acc >> (NQB * NB)) | (qword_t(row) << (NQB * NB * (NQR - 1)));
                    // (the last stage has 7 angles and the others of its 28 rows are not used)
                    if (i == NQR - 1) {
                        if (k < NSTAGES || q == NQR - 1) { Q[a] = acc; words.write(acc); a++; }
                        i = 0;
                    } else i++;
                }
            }
            wp[k] = wp[k] == QL_[k] - 1 ? ap_uint<5>(0) : ap_uint<5>(wp[k] + 1);
        }
    synthesis:
        for (int k = NSTAGES; k >= 0; k--) {
            const int r = t - Y_[k];
            if (r < 0 || r >= NROWS) continue;
            const int nw = qgWords(k), a = QO_[k] + (rp[k] * NGL + rg.sy[k].g0) * nw, m = (rg.sy[k].g1 - rg.sy[k].g0) * nw;
        stored:
            for (int i = 0; i < m; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NGL * QW
                words.write(Q[a + i]);
            }
            rp[k] = rp[k] == QL_[k] - 1 ? ap_uint<5>(0) : ap_uint<5>(rp[k] + 1);
        }
    }
}

//---------------------------------------------------------------------------
// The rotations of all stages, and the extension of the rotated blocks on their way out
struct signs_t { ap_uint<PA> aW, sW, aU[NS], sU[NS]; ap_uint<NDEC> keep; };
constexpr int E3 = 0;                                  // places of the block rows of the synthesis in S
constexpr int M4 = NSTAGES;                            // and of the masked outputs of the analysis
hw_t sums(const blk_t &y) { hw_t h; for (int j = 0; j < PS; j++) h.v[j] = y.v[j] + y.v[PS + j]; return h; }
hw_t difs(const blk_t &y) { hw_t h; for (int j = 0; j < PS; j++) h.v[j] = y.v[j] - y.v[PS + j]; return h; }
void rotate(hls::stream<blk_t> &own, hls::stream<qword_t> &words, part_t p, signs_t sg, hls::stream<back_t> &back, hls::stream<blk_t> &out)
{
    rngs_t rg; allRanges(p, rg);
    static blk_t S[(NSTAGES + 1 + EXTRA) * LW];        // inputs of the synthesis of stages 0 to 3, outputs of stage 4
#pragma HLS AGGREGATE variable = S
#pragma HLS BIND_STORAGE variable = S type = ram_s2p impl = bram
    static hw_t Own[2 * LW], Mov[2 * LW];              // halves of the block row before (vertical extensions)
#pragma HLS AGGREGATE variable = Own
#pragma HLS AGGREGATE variable = Mov
#pragma HLS BIND_STORAGE variable = Own type = ram_s2p impl = bram
#pragma HLS BIND_STORAGE variable = Mov type = ram_s2p impl = bram
    hw_t keepC[2][4];                                  // what would leave the frame at its last column
#pragma HLS ARRAY_PARTITION variable = keepC type = complete dim = 1
    static_assert(2 + EXTRA <= 4, "keepC");
    coef_t v[NB][NTG][NDEC];
#pragma HLS ARRAY_PARTITION variable = v type = complete dim = 1
#pragma HLS ARRAY_PARTITION variable = v type = complete dim = 3
    qword_t qa[NTG * QW];
    const int nCols = (NCOLS - p.base < LW) ? int(NCOLS - p.base) : LW;
    const bool right = p.base + nCols == NCOLS;        // the part holds the last column of the frame
iterations:
    for (int t = 0; t < NT_; t++) {
    steps:
        for (int it = 0; it < 2 * NS; it++) {
            const bool synth = it >= NS;
            const int k = synth ? 2 * NS - 1 - it : it, r = t - (synth ? Y_[k] : A_[k]);
            // after the last block row the upward extensions have one more to send
            const bool extra = k == 3 && r == NROWS;
            if (r < 0 || (r >= NROWS && !extra)) continue;
            const rng_t g = synth ? rg.sy[k] : rg.an[k];
            const int nw = qgWords(k), w0 = k == 0 ? 0 : NQ5, ns = nSlots(k);
            const int sBase = (synth && k == NSTAGES ? M4 + (r % (1 + EXTRA)) : k) * LW;
            hw_t po;                                   // own half of the block before (extension to the left)
            hw_t pm;                                   // moved half of the block before (to the right)
            for (int j = 0; j < PS; j++) {
#pragma HLS UNROLL
                po.v[j] = 0; pm.v[j] = 0;
            }
        tiles:
            for (col_t g0 = g.g0; g0 < g.g1; g0 += NTG) {
#pragma HLS LOOP_TRIPCOUNT max = (NGL + NTG - 1) / NTG
                const int ng = (g.g1 - g0 < NTG) ? int(g.g1 - g0) : NTG;
                const bool lastTile = g0 + ng == g.g1;
                if (!extra) {
                    const int nb = ng * NB, nq = ng * nw, nl = nb > nq ? nb : nq;
                    ap_uint<3> lb = 0; ap_uint<5> lg = 0, wg = 0; ap_uint<4> ww = 0;
                load:
                    for (int i = 0; i < nl; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NTG * QW
                        if (i < nb) {
                            blk_t y;
                            if (synth) y = S[sBase + g0 * NB + i]; else y = own.read();
                            for (int j = 0; j < PA; j++) {
                                v[lb][lg][j] = flip(synth && k == 0 && sg.sW[j], y.v[j]);
                                v[lb][lg][PS + j] = flip(synth && sg.sU[k][j], y.v[PS + j]);
                            }
                            if (lb == NB - 1) { lb = 0; lg++; } else lb++;
                        }
                        if (i < nq) {
                            qa[wg * QW + w0 + ww] = words.read();
                            if (ww == nw - 1) { ww = 0; wg++; } else ww++;
                        }
                    }
                    ap_uint<5> st = 0, gg = 0;
                rotations:
                    for (int i = 0; i < ns * NTG; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NROT * NTG
#pragma HLS DEPENDENCE variable = v type = inter direction = RAW dependent = true distance = NTG
#pragma HLS DEPENDENCE variable = v type = inter direction = WAR false
                        const int sl = synth ? int(ns - 1 - st) : int(st);
                        int ka = sl, kb = sl; bool ha = true, enb = false;
                        if (k == 0) { ha = false; enb = true; }
                        else if (k < NSTAGES) { ka = SLOTA[sl]; kb = SLOTB[sl]; enb = kb >= 0; if (!enb) kb = ka; }
                        const int ita = (ha ? PS : 0) + GTOP[ka], iba = (ha ? PS : 0) + GBTM[ka], itb = PS + GTOP[kb], ibb = PS + GBTM[kb];
                        const qword_t qwa = qa[gg * QW + (ha ? NQ5 : 0) + KWORD[ka]], qwb = qa[gg * QW + NQ5 + KWORD[kb]];
                        for (int b = 0; b < NB; b++) {
#pragma HLS UNROLL
                            const q_t a = angleOf(qwa, KPLACE[ka], b, 0), c = angleOf(qwb, KPLACE[kb], b, 0);
                            givens2(v[b][gg], ita, iba, cospi(a), sinpi(a), itb, ibb, cospi(c), sinpi(c), enb, synth, gg < ng);
                        }
                        if (gg == NTG - 1) { gg = 0; st++; } else gg++;
                    }
                }
                // out: sign flips (analysis) and the extension towards the next step; to the left one block more at the end
                const bool left = k == 1, toRight = synth ? k == 2 : k == 0;
                const int dir = synth ? 1 : 0, no = ng * NB + (left && lastTile ? 1 : 0);
                const ap_uint<2> kc = ap_uint<12>(r) % (2 + EXTRA);
                ap_uint<3> ob = 0; ap_uint<5> og = 0;
            store:
                for (int i = 0; i < no; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NTG * NB
#pragma HLS DEPENDENCE variable = Own type = inter false
#pragma HLS DEPENDENCE variable = Mov type = inter false
#pragma HLS DEPENDENCE variable = keepC type = inter false
                    const bool real = i < ng * NB;
                    const col_t u = g0 * NB + i;
                    blk_t x;
                    for (int j = 0; j < PA; j++) {
                        x.v[j] = flip(!synth && k == 0 && sg.aW[j], v[ob][og][j]);
                        x.v[PS + j] = flip(!synth && sg.aU[k][j], v[ob][og][PS + j]);
                    }
                    if (ob == NB - 1) { ob = 0; og++; } else ob++;
                    const hw_t ys = sums(x), yd = difs(x);
                    const hw_t mo = Own[dir * LW + u % LW], mm = Mov[dir * LW + u % LW], kp = keepC[dir][kc];
                    const bool down = synth ? k == 4 : k == 2, up = k == 3;
                    const bool t1 = synth ? (k == 1 || k == 3) : (k == 0 || k == 2);   // the difference moves
                    hw_t sumv, difv;                   // of the block that comes out
                    for (int j = 0; j < PS; j++) {
                        const wide_t own1 = t1 ? ys.v[j] : yd.v[j], mov1 = t1 ? yd.v[j] : ys.v[j];
                        wide_t o, z;
                        if (toRight) { o = own1; z = (i == 0 && g0 == g.g0) ? wide_t(0) : pm.v[j]; }
                        else if (left) { o = po.v[j]; z = (right && u == nCols) ? kp.v[j] : (real ? mov1 : wide_t(0)); }
                        else if (down) { o = own1; z = r == 0 ? wide_t(0) : mm.v[j]; }
                        else { o = mo.v[j]; z = extra ? mm.v[j] : mov1; }
                        sumv.v[j] = t1 ? o : z; difv.v[j] = t1 ? z : o;
                        if (toRight && right && u == nCols - 1) keepC[dir][kc].v[j] = mov1;
                        po.v[j] = own1; pm.v[j] = mov1;
                    }
                    if (up && !extra) { hw_t o; for (int j = 0; j < PS; j++) o.v[j] = t1 ? ys.v[j] : yd.v[j]; Own[dir * LW + u] = o; }
                    if (down) { hw_t m; for (int j = 0; j < PS; j++) m.v[j] = t1 ? yd.v[j] : ys.v[j]; Mov[dir * LW + u] = m; }
                    blk_t e;
                    for (int j = 0; j < PS; j++) { e.v[j] = halfOf(sumv.v[j] + difv.v[j]); e.v[PS + j] = halfOf(sumv.v[j] - difv.v[j]); }
                    const col_t ue = left ? col_t(u - 1) : u;
                    const lin_t re = up ? r - 1 : r;
                    const bool valid = (!left || !(i == 0 && g0 == g.g0)) && (!up || r > 0);
                    if (!synth) {
                        back_t q;
                        for (int j = 0; j < NHALF; j++) { q.l.v[j] = e.v[j]; q.h.v[j] = e.v[NHALF + j]; }
                        q.k = k + 1; q.r = re; q.u = ue; q.we = valid && k < NSTAGES; q.done = real && !extra;
                        back.write(q);
                    }
                    blk_t m = x;
                    if (!synth && k == NSTAGES) for (int j = 0; j < NDEC; j++) if (!sg.keep[j] || j > PS) m.v[j] = 0;
                    const bool toM = !synth && k == NSTAGES, toE = synth && k > 0 && valid;
                    if (toM || toE) S[(toM ? int(M4 + (r % (1 + EXTRA))) : k - 1) * LW + (toM ? u : ue)] = toM ? m : e;
                    const ap_int<12> f = p.base + u;
                    if (synth && k == 0 && f >= p.s && f < p.e) out.write(x);
                }
            }
        }
    }
}

//---------------------------------------------------------------------------
// Inverse DCT of the core columns, in the order of the frame
void idct(hls::stream<blk_t> &in, const float cv[NDEC * NDEC], part_t p, hls::stream<px2_t> &out)
{
    cvh_t cvh[NDEC][NDEC];
#pragma HLS ARRAY_PARTITION variable = cvh type = complete dim = 1
    for (int i = 0; i < NDEC * NDEC; i++) {
#pragma HLS PIPELINE II = 1
        cvh[i % NDEC][i / NDEC] = cvh_t(cv[i]);
    }
    blk_t L[LW];
#pragma HLS AGGREGATE variable = L
    const int n = p.e - p.s;
lines:
    for (int r = 0; r < NROWS; r++) {
    get:
        for (int u = 0; u < n; u++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = LW
            L[u] = in.read();
        }
        ap_uint<2> iv = 0; ap_uint<1> hh = 0; col_t u = 0;
    pixels:
        for (int i = 0; i < MY * n * MX / 2; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = MY * LW * MX / 2
            const blk_t y = L[u];
            px2_t q;
            for (int h = 0; h < 2; h++) {
                const int m = (2 * hh + h) * MY + iv;
                ap_fixed<40, 6> acc = 0;
                for (int j = 0; j < NDEC; j++) acc += cvh[j][m] * y.v[j];
                q.v[h] = (float)pix_t(acc);
            }
            out.write(q);
            if (hh == 1) { if (u == n - 1) { u = 0; iv++; } else u++; }
            hh = !hh;
        }
    }
}
void store(hls::stream<px2_t> &in, part_t p, px2_t *dst)
{
    const int n = (p.e - p.s) * MX / 2;
rows:
    for (int y = 0; y < SZY; y++) {
    row:
        for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = LW * MX / 2
            dst[(y * SZX + p.s * MX) / 2 + i] = in.read();
        }
    }
}

void frame(hls::burst_maxi<px2_t> src, px2_t *dst, const float cv1[NDEC * NDEC], const float cv2[NDEC * NDEC], signs_t sg,
           const wraw_t *wmem, const braw_t *bmem, const float *lnmem, part_t p)
{
#pragma HLS DATAFLOW
#pragma HLS STABLE variable = sg
    TASKS_BEGIN
    hls::stream<blk_t, 32> dcts;
    hls::stream<job_t, 8> jobs;
    hls::stream<nbr_t, 64> nbrs;
    hls::stream<blk_t, DEEP> own;
    hls::stream<back_t, DEEP> back;
    hls::stream<estdf_fl::ctag_t, 16> tags;
    hls::stream<row_t, FIFO> features;
    hls::stream<arow_t, DEEP> angles;
    hls::stream<qword_t, DEEP> words;
    hls::stream<blk_t, 2 * LW> outs;
    hls::stream<px2_t, 1024> pixels;
#pragma HLS BIND_STORAGE variable = own type = fifo impl = bram
#pragma HLS BIND_STORAGE variable = back type = fifo impl = bram
#pragma HLS BIND_STORAGE variable = angles type = fifo impl = bram
#pragma HLS BIND_STORAGE variable = words type = fifo impl = bram
    TASK(dct(src, cv1, p, dcts))
    TASK(schedule(p, jobs))
    TASK(read_blocks(jobs, dcts, back, p, nbrs, own, tags))
    TASK(serialize(nbrs, features))
    TASK(estdf_fl::est_engine(features, angles, wmem, bmem, lnmem, tags, true))
    TASK(angle_words(angles, p, words))
    TASK(rotate(own, words, p, sg, back, outs))
    TASK(idct(outs, cv2, p, pixels))
    TASK(store(pixels, p, dst))
    TASKS_END
}
} // namespace fl

// src and dst: the frame in the order of a camera, pixel rows from top to bottom, two pixels side by side to a word;
// prm as for salsun2d_band_df; the core block columns s..e-1, from a part that starts at column base
extern "C" void flow_top(hls::burst_maxi<bdf::px2_t> src, bdf::px2_t *dst, const float *prm, const estdf::wraw_t *wmem,
                         const estdf::braw_t *bmem, const float *lnmem, int s, int e, int base)
{
#pragma HLS INTERFACE m_axi port = src offset = slave bundle = gmem5 depth = SZY * SZX / 2 max_read_burst_length = 64 num_read_outstanding = 16
#pragma HLS INTERFACE m_axi port = dst offset = slave bundle = gmem0 depth = SZY * SZX / 2
#pragma HLS INTERFACE m_axi port = prm offset = slave bundle = gmem1 depth = 368
#pragma HLS INTERFACE m_axi port = wmem offset = slave bundle = gmem2 depth = estdf::NWORDS
#pragma HLS INTERFACE m_axi port = bmem offset = slave bundle = gmem3 depth = estdf::NBIAS
#pragma HLS INTERFACE m_axi port = lnmem offset = slave bundle = gmem4 depth = 2 * estdf::NLN
    using namespace fl;
    float cv1[NDEC * NDEC], cv2[NDEC * NDEC];
    signs_t sg;
parameters:
    for (int i = 0; i < 368; i++) {
#pragma HLS PIPELINE II = 1
        const float q = prm[i]; const bool neg = q < 0; const int j = i % PA;
        if (i < P_MASK) { cv1[i] = q; cv2[i] = q; }
        else if (i < P_V0W) sg.keep[i - P_MASK] = q != 0;
        else if (i < P_V0U) sg.aW[j] = neg;
        else if (i < P_V0TW) sg.aU[0][j] = neg;
        else if (i < P_V0TU) sg.sW[j] = neg;
        else if (i < P_MUS) sg.sU[0][j] = neg;
        else if (i < P_SYNMUS) sg.aU[1 + (i - P_MUS) / PA][j] = neg;
        else sg.sU[1 + (i - P_SYNMUS) / PA][j] = neg;
    }
    part_t p; p.s = s; p.e = e; p.base = base;
    frame(src, dst, cv1, cv2, sg, wmem, bmem, lnmem, p);
}
