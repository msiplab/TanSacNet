// band_df.cpp: see band_df.h
//
// Copyright (c) 2026, Shogo MURAMATSU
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

#include "sin_table.h"

namespace bdf {

// Stage configuration (salsun2d_hls_layout): shifts [v h] and targets
// (1: the difference half is shifted, 2: the sum half)
constexpr int SHIFT[NSTAGES][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
constexpr int TARGET[NSTAGES] = {1, 2, 1, 2};
constexpr int SYNSHIFT[NSTAGES][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}};
constexpr int SYNTARGET[NSTAGES] = {1, 2, 1, 2};
constexpr int CH0[NEST] = {1, 8, 8, 8, 8};    // first input channel of each estimator (0-based)
constexpr int NCH[NEST] = {15, 8, 8, 8, 8};
static_assert(NB <= 8, "gather reads the NB blocks of the next neighbor within a neighbor (8 channels or more)");
constexpr int NZ0 = 7;                         // leading zero angles of W (stage 0)
static_assert((NZ0 + NQPAD) / NQR == 1, "rotate zeros the first word of W and starts within the second");

// Pairs of the Givens rotations: (0,1), (0,2), ..., (0,7), (1,2), ..., (6,7)
const int GTOP[NROT] = {0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6};
const int GBTM[NROT] = {1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 4, 5, 6, 7, 5, 6, 7, 6, 7, 7};

// The 28 rotations of a half in NSLOT steps of two rotations of disjoint
// pairs (SLOTB < 0: one), in an order of their dependencies (a rotation
// after the earlier ones that share a channel with it): rotations of
// disjoint pairs commute, also rounded, so that the result is that of the
// 28 in turn bit by bit. The transpose takes the steps in reverse order.
// (A list schedule by the longest path; 13 levels, 4 rotations at most.)
// Stage 0 rotates W and U at once (rotation k of each), and the last stage
// its PA-1 rotations (all of channel 0) one at a time
constexpr int NSLOT = 16;
const int SLOTA[NSLOT] = {0, 1, 2, 3, 4, 13, 10, 6, 15, 12, 19, 20, 21, 24, 26, 27};
const int SLOTB[NSLOT] = {-1, -1, 7, 8, 9, 5, 14, 11, 18, 16, 17, 22, 23, 25, -1, -1};
// The word (of the words of a half) and the place in it of angle k
// (band_df.h), as tables: rotateTile looks up k, and a division by NQR of
// a looked-up k took a divider of 36 cycles
constexpr int kWord(int k) { return (k + NQPAD) / NQR; }
constexpr int kPlace(int k) { return (k + NQPAD) % NQR; }
const ap_uint<3> KWORD[NROT] = {kWord(0), kWord(1), kWord(2), kWord(3), kWord(4), kWord(5), kWord(6), kWord(7), kWord(8), kWord(9),
                                kWord(10), kWord(11), kWord(12), kWord(13), kWord(14), kWord(15), kWord(16), kWord(17), kWord(18), kWord(19),
                                kWord(20), kWord(21), kWord(22), kWord(23), kWord(24), kWord(25), kWord(26), kWord(27)};
const ap_uint<3> KPLACE[NROT] = {kPlace(0), kPlace(1), kPlace(2), kPlace(3), kPlace(4), kPlace(5), kPlace(6), kPlace(7), kPlace(8), kPlace(9),
                                 kPlace(10), kPlace(11), kPlace(12), kPlace(13), kPlace(14), kPlace(15), kPlace(16), kPlace(17), kPlace(18), kPlace(19),
                                 kPlace(20), kPlace(21), kPlace(22), kPlace(23), kPlace(24), kPlace(25), kPlace(26), kPlace(27)};
static_assert(NROT == 28 && NQ5 <= 7 && NQR <= 7, "the tables of the angle places");
constexpr int nSlots(int s) { return s == 0 ? NROT : (s == NSTAGES ? NROT_LAST : NSLOT); }

// The sign parameters (mus) are +-1 and the mask 0 or 1: they are applied
// as sign flips and zeros, which equal the products
coef_t flip(bool neg, coef_t v)
{
    return neg ? coef_t(-v) : v;
}

// Two Givens rotations of disjoint pairs of channels of a block at once
// ([c -s; s c] or its transpose; every channel is read once, and written
// (if en) only where it changes, so that every channel memory has one read
// and one write per cycle)
coef_t rot1(coef_t a, coef_t b, cs_t c, cs_t sn) { return coef_r_t(c * a - sn * b); }
void givens2(coef_t v[NDEC], int ita, int iba, cs_t ca, cs_t sa, int itb, int ibb, cs_t cb, cs_t sb,
             bool enb, bool transposed, bool en)
{
    coef_t x[NDEC];
    for (int j = 0; j < NDEC; j++) x[j] = v[j];
    const cs_t na = transposed ? cs_t(-sa) : sa, nb = transposed ? cs_t(-sb) : sb;
    const coef_t ta = x[ita], ba = x[iba], tb = x[itb], bb = x[ibb];
    const coef_t ota = rot1(ta, ba, ca, na), oba = rot1(ba, ta, ca, cs_t(-na));
    const coef_t otb = rot1(tb, bb, cb, nb), obb = rot1(bb, tb, cb, cs_t(-nb));
    for (int j = 0; j < NDEC; j++) {
        if (en && j == ita) v[j] = ota;
        else if (en && j == iba) v[j] = oba;
        else if (en && enb && j == itb) v[j] = otb;
        else if (en && enb && j == ibb) v[j] = obb;
    }
}

int wrap(int i, int n)
{
    return i < 0 ? i + n : (i >= n ? i - n : i);
}

// sin(pi q) and cos(pi q) from the table (sin_table.h) interpolated linearly
// a block of a band buffer, from or to its two banks
blk_t ld(const half_t L[NBLK], const half_t H[NBLK], int i)
{
#pragma HLS INLINE
    const half_t l = L[i], h = H[i];
    blk_t b;
    for (int j = 0; j < NHALF; j++) {
        b.v[j] = l.v[j];
        b.v[NHALF + j] = h.v[j];
    }
    return b;
}

void st(half_t L[NBLK], half_t H[NBLK], int i, const blk_t &b)
{
#pragma HLS INLINE
    half_t l, h;
    for (int j = 0; j < NHALF; j++) {
        l.v[j] = b.v[j];
        h.v[j] = b.v[NHALF + j];
    }
    L[i] = l;
    H[i] = h;
}

cs_t sinpi(q_t q)
{
    const ap_uint<18> u = q.range(17, 0);      // (q mod 2) * 2^17
    const ap_uint<11> i = u >> 7;
    const ap_uint<7> fr = u & 127;
    const stab_t t0 = SIN_TABLE[i], t1 = SIN_TABLE[i + 1];
    const ap_fixed<32, 2> s = t0 + (t1 - t0) * fr / 128;
    return cs_t(s);
}
cs_t cospi(q_t q)
{
    q_t h = 0.5;
    q_t qq = q + h;                            // wraps into [-1, 1)
    return sinpi(qq);
}

// Angle (radians, accumulator format) into theta/pi [NQA NQA-1]: rounded
// to [27 21], times 1/pi in [18 18], rounded and wrapped
// (salsun2d_round_angle with NQA bits)
ap_fixed<NQA, 1> toAngle(acc_t v)
{
    const ap_fixed<27, 6, AP_RND, AP_SAT> a = v;
    // 1/pi rounded to 18 bits; below 1/2, so 17 bits hold it and the
    // product fits one DSP (as two DSPs, wide products were wrong on the card)
    const ap_ufixed<17, -1> c = 0.31830988618379067;
    const ap_fixed<NQA, 1, AP_RND, AP_WRAP> q = a * c;
    return q;
}

// The stored angle: the offset of an angle from its center c (units of
// 2^(1-NQA), wrapped), saturated to NQB bits
ap_uint<NQB> encodeAngle(ap_fixed<NQA, 1> q, qctr_t c)
{
    ap_int<NQA> qi;
    qi.range(NQA - 1, 0) = q.range(NQA - 1, 0);
    ap_int<NQA> d = qi - c;                    // wrapped
    if (NQB < NQA) {
        const int lim = 1 << (NQB - 1);
        if (d < -lim) d = -lim;
        if (d > lim - 1) d = lim - 1;
    }
    return d.range(NQB - 1, 0);
}

// The centers of the angles of stage s from prm: W (stage 0) and U
void loadCenters(const float prm[NPRM], int s, qctr_t ctrW[NROT], qctr_t ctrU[NROT])
{
    const int baseU = (s == 0) ? P_CTR + NROT : P_CTR + (s + 1) * NROT;
    const int nRot = (s == NSTAGES) ? NROT_LAST : NROT;
    for (int k = 0; k < NROT; k++) {
#pragma HLS PIPELINE II = 1
        ctrW[k] = (s == 0 && k >= NZ0) ? qctr_t((int)prm[P_CTR + k]) : qctr_t(0);   // zero angles: stored as 0
        ctrU[k] = (k < nRot) ? qctr_t((int)prm[baseU + k]) : qctr_t(0);
    }
}

//---------------------------------------------------------------------------
// Requests the rows of the band with halo for the MX pixel columns of block
// column c, in runs up to the bottom of the frame (then on from the top)
void requestColumn(hls::burst_maxi<px2_t> &src, int c, int row0)
{
    for (int ih = 0; ih < MX; ih++) {
        const int base = (c * MX + ih) * SZY;
        int row = row0;
    runs:
        for (int i0 = 0; i0 < SUBROWS * MY;) {
#pragma HLS LOOP_TRIPCOUNT max = 2
            const int n = (SZY - row < SUBROWS * MY - i0) ? SZY - row : SUBROWS * MY - i0;
            src.read_request((base + row) / 2, n / 2);
            i0 += n;
            row = 0;
        }
    }
}

// Block DCT of the band: src (column-major frame) -> Y. Rows of the band
// with halo wrap around the frame (circular boundary). The runs of the
// next column are requested while the first pixels of a column are read,
// so that the latency of the bursts overlaps (one run at a time cost about
// 200 cycles each), and the pixels of a column are read while the blocks
// of the previous one are transformed (two buffers)
static_assert(MX * MY == NDEC, "a column of pixels takes as many cycles as its coefficients");
void blockDct(hls::burst_maxi<px2_t> src, const float prm[NPRM], int r0, half_t YL[NBLK], half_t YH[NBLK], bool en)
{
    if (!en) return;
    cvh_t cvh[NDEC][NDEC];
#pragma HLS ARRAY_PARTITION variable = cvh type = complete dim = 2
    for (int i = 0; i < NDEC * NDEC; i++) {
#pragma HLS PIPELINE II = 1
        cvh[i % NDEC][i / NDEC] = cvh_t(prm[P_CVH + i]);   // Cvh(k,n) at k + 16 n
    }
    // two buffers, a bank per pixel of a block (iv + ih MY), a word per block row
    pix_t px[2][NDEC][SUBROWS];
#pragma HLS ARRAY_PARTITION variable = px type = complete dim = 1
#pragma HLS ARRAY_PARTITION variable = px type = complete dim = 2
    const int row0 = wrap(r0 - HALO, NROWS) * MY;
    // the runs of a pixel column: to the bottom of the frame, then from the top
    const int n1 = (SZY - row0 < SUBROWS * MY) ? SZY - row0 : SUBROWS * MY, n2 = SUBROWS * MY - n1;
    requestColumn(src, 0, row0);
columns:
    for (int c = 0; c <= NCOLS; c++) {
        const int wb = c & 1;
        const int next0 = (c + 1) * MX * SZY;  // the first pixel column of the next block column
        int ih = 0, i = 0;                     // the pixels read: column ih, rows i and i + 1 of the band
        int r = 0, k = 0;                      // the coefficients: k and k + 1 of block row r (column c - 1)
        coef_t yv[NDEC];
#pragma HLS ARRAY_PARTITION variable = yv type = complete
    step:
        // two pixels and two coefficients per cycle
        for (int t = 0; t < SUBROWS * NDEC / 2; t++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = px inter false
#pragma HLS DEPENDENCE variable = px intra false
            // the runs of the next column, one request per cycle in the first cycles
            if (c + 1 < NCOLS && t < 2 * MX) {
                const int base = next0 + (t / 2) * SZY;
                if (t % 2 == 0) {
                    src.read_request((base + row0) / 2, n1 / 2);
                } else if (n2 > 0) {
                    src.read_request(base / 2, n2 / 2);
                }
            }
            if (c < NCOLS) {
                const px2_t p = src.read();
                px[wb][i % MY + ih * MY][i / MY] = pix_t(p.v[0]);
                px[wb][(i + 1) % MY + ih * MY][i / MY] = pix_t(p.v[1]);
            }
            if (c > 0) {
                for (int u = 0; u < 2; u++) {
                    ap_fixed<40, 6> acc = 0;
                    for (int j = 0; j < NDEC; j++) acc += cvh[k + u][j] * px[1 - wb][j][r];
                    yv[k + u] = coef_rs_t(acc);
                }
                if (k == NDEC - 2) {
                    blk_t y;
                    for (int j = 0; j < NDEC; j++) y.v[j] = yv[j];
                    st(YL, YH, (c - 1) * SUBROWS + r, y);
                }
            }
            if (i == SUBROWS * MY - 2) { i = 0; ih++; } else { i += 2; }
            if (k == NDEC - 2) { k = 0; r++; } else { k += 2; }
        }
    }
}

// Inverse block DCT of the band rows (without halo) -> dst, as two tasks:
// the pixels of a column are transformed while those of the previous one
// are stored. The transform sends the pixels in the order of the frame
// (pixel column ih, then the rows), reading a block once per pixel column
void idctTransform(const half_t YL[NBLK], const half_t YH[NBLK], const float prm[NPRM], hls::stream<px2_t> &pixels)
{
    cvh_t cvh[NDEC][NDEC];
#pragma HLS ARRAY_PARTITION variable = cvh type = complete dim = 1
    for (int i = 0; i < NDEC * NDEC; i++) {
#pragma HLS PIPELINE II = 1
        cvh[i % NDEC][i / NDEC] = cvh_t(prm[P_CVH + i]);
    }
    int c = 0, ih = 0, rr = 0, iv = 0;
pixels:
    for (int i = 0; i < NCOLS * MX * BAND * MY / 2; i++) {
#pragma HLS PIPELINE II = 1
        const blk_t y = ld(YL, YH, c * SUBROWS + HALO + rr);
        px2_t p;                       // pixels iv and iv + 1
        for (int u = 0; u < 2; u++) {
            const int n = ih * MY + iv + u;
            ap_fixed<40, 6> acc = 0;
            for (int k = 0; k < NDEC; k++) {
                acc += cvh[k][n] * y.v[k];
            }
            p.v[u] = (float)pix_t(acc);
        }
        pixels.write(p);
        if (iv == MY - 2) {
            iv = 0;
            if (rr == BAND - 1) {
                rr = 0;
                if (ih == MX - 1) {
                    ih = 0;
                    c++;
                } else {
                    ih++;
                }
            } else {
                rr++;
            }
        } else {
            iv += 2;
        }
    }
}
void idctStore(hls::stream<px2_t> &pixels, int r0, px2_t *dst)
{
columns:
    for (int c = 0; c < NCOLS; c++) {
    store:
        for (int ih = 0; ih < MX; ih++) {
            for (int i = 0; i < BAND * MY / 2; i++) {
#pragma HLS PIPELINE II = 1
                dst[((c * MX + ih) * SZY + r0 * MY) / 2 + i] = pixels.read();
            }
        }
    }
}
void blockIdctTasks(const half_t YL[NBLK], const half_t YH[NBLK], const float prm[NPRM], int r0, px2_t *dst)
{
#pragma HLS DATAFLOW
    hls::stream<px2_t, MX * BAND * MY> pixels;     // two columns
    idctTransform(YL, YH, prm, pixels);
    idctStore(pixels, r0, dst);
}
void blockIdct(const half_t YL[NBLK], const half_t YH[NBLK], const float prm[NPRM], int r0, px2_t *dst, bool en)
{
    if (en) blockIdctTasks(YL, YH, prm, r0, dst);
}

// The inverse DCT of band rows rPrev (from B, if idct) and the DCT of band
// rows r0 (to A, if dct) at the same time: the two use different buffers
// and ports (dst, src), so that the inverse DCT of a band overlaps the DCT
// of the next. prm and prm2 are two copies of the small parameters
void idctAndDct(hls::burst_maxi<px2_t> src, px2_t *dst, const float prm[NPRM], const float prm2[NPRM],
                const half_t BL[NBLK], const half_t BH[NBLK], half_t AL[NBLK], half_t AH[NBLK], int rPrev, int r0, bool idct, bool dct)
{
#pragma HLS DATAFLOW
    blockIdct(BL, BH, prm2, rPrev, dst, idct);
    blockDct(src, prm, r0, AL, AH, dct);
}

//---------------------------------------------------------------------------
// Atom extension: the difference (target 1) or sum (target 2) half of each
// block taken from the block shifted by [sv sh] (circular in the band rows
// and the frame columns); target 0 copies the blocks
// (a + b) / 2 of two sums of coefficients, rounded: the bits of the sum
// taken one integer bit lower
typedef ap_fixed<COEF_W + 2, COEF_I + 2> sum2_t;
coef_t halfOf(sum2_t v)
{
    ap_fixed<COEF_W + 2, COEF_I + 1> h;
    h.range(COEF_W + 1, 0) = v.range(COEF_W + 1, 0);
    return coef_rs_t(h);
}
void atomExtension(const half_t YinL[NBLK], const half_t YinH[NBLK], half_t YoutL[NBLK], half_t YoutH[NBLK], int sv, int sh, int target,
                   bool leaves)
{
#if LOCAL_EXT
    // the coefficients that would cross the frame stay here until the next extension brings them back
    static ap_fixed<COEF_W + 1, COEF_I + 1> keep[NCOLS + SUBROWS][PS];
#endif
columns:
    for (int c = 0; c < NCOLS; c++) {
        const int cs = wrap(c - sh, NCOLS);
    rows:
        for (int r = 0; r < SUBROWS; r++) {
#pragma HLS PIPELINE II = 1
            const int rs = wrap(r - sv, SUBROWS);
            const blk_t y = ld(YinL, YinH, c * SUBROWS + r);
            const blk_t z = ld(YinL, YinH, cs * SUBROWS + rs);
            blk_t o;
#if LOCAL_EXT
            const bool cross = (c - sh < 0 || c - sh >= NCOLS || r - sv < 0 || r - sv >= SUBROWS) && target != 0;
#endif
            for (int j = 0; j < PS; j++) {
                ap_fixed<COEF_W + 1, COEF_I + 1> ys, yd;
                if (target == 1) {
                    ys = y.v[j] + y.v[PS + j];
                    yd = z.v[j] - z.v[PS + j];
                } else {
                    ys = z.v[j] + z.v[PS + j];
                    yd = y.v[j] - y.v[PS + j];
                }
#if LOCAL_EXT
                if (cross) {
                    ap_fixed<COEF_W + 1, COEF_I + 1> &m = (target == 1) ? yd : ys, &kp = keep[sh != 0 ? NCOLS + r : c][j];
                    if (leaves) { kp = m; m = 0; } else m = kp;
                }
#endif
                o.v[j] = halfOf(ys + yd);
                o.v[PS + j] = halfOf(ys - yd);
            }
            st(YoutL, YoutH, c * SUBROWS + r, (target == 0) ? y : o);
        }
    }
}

//---------------------------------------------------------------------------
// Analysis stage s (0: initial rotation, 1..4: intermediate)

struct group_blk_t {              // the NB blocks of a group
    blk_t b[NB];
};

// Gathers the state of every group of the band for the estimator of
// stage s (one row of NB lanes per cycle): the coefficients of the
// neighbors times 2^LN_SCALE_BITS, rounded to the signal format (the
// estimator normalizes them, est_df.h); forwards the blocks themselves to
// the rotation
sig_t toState(coef_t v)
{
    const ap_fixed<18, 7 - LN_SCALE_BITS, AP_RND, AP_SAT> t = v;
    sig_t f;
    f.range(17, 0) = t.range(17, 0);
    return f;
}
// Boundary termination: whether the block of column c and row r of the band
// is one that stage s terminates (salsun2d_extract_params: 'Right' in stage
// 1, 'Down' in stage 3); rTop and rBot are the rows of the band that are
// the first and the last of the frame (SUBROWS or more if it does not hold
// them)
bool terminated(int s, int c, int r, int rTop)
{
#pragma HLS INLINE
    return (s == 1 && c == 0) || (s == 3 && r == rTop);
}
static_assert(SHIFT[0][1] == 1 && SHIFT[2][0] == 1, "terminated follows SHIFT");
// Whether the neighbor (dv, dh), 0 to 2 each, of the block of column c and
// row r is zero for the estimator: beyond the frame, or terminated
bool zeroState(int s, int c, int r, int dv, int dh, int rTop, int rBot)
{
#pragma HLS INLINE
    const bool beyond = (dh == 0 && c == 0) || (dh == 2 && c == NCOLS - 1) || (dv == 0 && r == rTop) || (dv == 2 && r == rBot);
    return beyond || terminated(s, c - 1 + dh, r - 1 + dv, rTop);
}
void gather(const half_t YL[NBLK], const half_t YH[NBLK], int s, bool synth, int rTop, int rBot,
            hls::stream<row_t> &features, hls::stream<blk_t> &blocks)
{
    if (synth) {            // the synthesis takes the blocks only (no estimator)
    all_blocks:
        for (int i = 0; i < NBLK; i++) {
#pragma HLS PIPELINE II = 1
            blocks.write(ld(YL, YH, i));
        }
        return;
    }
    const int ch0 = CH0[s], nCh = NCH[s];
    blk_t nb[NB], nx[NB];   // the blocks of a neighbor, and of the next
#pragma HLS ARRAY_PARTITION variable = nb type = complete
#pragma HLS ARRAY_PARTITION variable = nx type = complete
    // the neighbor (0, 0) of the first group
first_neighbor:
    for (int b = 0; b < NB; b++) {
#pragma HLS PIPELINE II = 1
        nb[b] = ld(YL, YH, (NCOLS - 1) * SUBROWS + wrap(b - 1, SUBROWS));
        if (TERMINATION) {                     // beyond the first column
            for (int i = 0; i < NDEC; i++) nb[b].v[i] = 0;
        }
    }
    // One loop over the groups and their neighbors (iv, ih), ih fastest, one
    // feature row per cycle: the blocks of the next neighbor are read one
    // per cycle in the first NB cycles of a neighbor, those of the neighbor
    // (0, 0) of the next group during the last neighbor of a group, and the
    // own blocks (the neighbor (1, 1)) go to the rotation as they are read
    const int nRows = 9 * nCh;
neighbors:
    for (int t = 0, c = 0, g = 0, n = 0, j = 0, iv = 0, ih = 1; t < NCOLS * NG * nRows; t++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NCOLS * NG * 135
        if (j < NB) {
            // the next neighbor (iv, ih) of this group, or (0, 0) of the next
            const bool next = (n == 8);
            const int cn = next ? ((g == NG - 1) ? c + 1 : c) : c;
            const int gn = next ? ((g == NG - 1) ? 0 : g + 1) : g;
            const int dv = next ? 0 : iv, dh = next ? 0 : ih;
            if (cn < NCOLS) {
                const blk_t y = ld(YL, YH, wrap(cn - 1 + dh, NCOLS) * SUBROWS + wrap(gn * NB + j - 1 + dv, SUBROWS));
                blk_t yz = y;
                if (TERMINATION && zeroState(s, cn, gn * NB + j, dv, dh, rTop, rBot)) {
                    for (int i = 0; i < NDEC; i++) yz.v[i] = 0;
                }
                nx[j] = yz;
                if (n == 3) blocks.write(y);   // the own block j
            }
        }
        row_t f;
        for (int b = 0; b < NB; b++) {
            f.v[b] = toState(nb[b].v[ch0 + j]);
        }
        features.write(f);
        if (j == nCh - 1) {
            for (int b = 0; b < NB; b++) nb[b] = nx[b];
            j = 0;
            if (n == 8) {
                n = 0;
                iv = 0;
                ih = 1;
                if (g == NG - 1) {
                    g = 0;
                    c++;
                } else {
                    g++;
                }
            } else {
                n++;
                if (ih == 2) {
                    ih = 0;
                    iv++;
                } else {
                    ih++;
                }
            }
        } else {
            j++;
        }
    }
}

// Angle k of block b of a group in its word of qmem (band_df.h), with
// its center c
q_t angleOf(const qword_t &w, int place, int b, qctr_t c)
{
    const int bit = NQB * (NB * place + b);
    ap_int<NQB> r;
    r.range(NQB - 1, 0) = w.range(bit + NQB - 1, bit);
    const ap_int<NQA> v = c + r;               // wrapped
    ap_fixed<NQA, 1> a;
    a.range(NQA - 1, 0) = v.range(NQA - 1, 0);
    return a;
}

// The rotations of the blocks of a tile, NLANE columns of the band at a
// time, two rotations of one block of every column per cycle (the steps of
// SLOTA and SLOTB; in stage 0 rotation k of W and of U, in the last stage
// one of its PA-1 rotations). The angles are those of the groups as in
// qmem (per column the words of W, then of U), ctr their centers (W, U).
// The same block comes again SUBROWS cycles later (the latency of a
// rotation is below it for the bands of a frame)
void rotateTile(coef_t v[NLANE][SUBROWS][NDEC], const qword_t qa[NLANE][2 * NQ5 * NG],
                const qctr_t ctr[2][NROT], int s, int nc, bool transposed)
{
#pragma HLS INLINE
    const int ns = nSlots(s);
    const int n = ns * SUBROWS;
    int st = 0, g = 0, b = 0;
rotations:
    for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NROT * SUBROWS
#pragma HLS DEPENDENCE variable = v type = inter direction = RAW dependent = true distance = SUBROWS
        const int sl = transposed ? ns - 1 - st : st;    // transposes in reverse order
        int ka, kb;
        bool ha, hb, enb;
        if (s == 0) {
            ka = sl; kb = sl; ha = false; hb = true; enb = true;
        } else if (s == NSTAGES) {
            ka = sl; kb = sl; ha = true; hb = true; enb = false;
        } else {
            ka = SLOTA[sl]; kb = SLOTB[sl]; ha = true; hb = true; enb = kb >= 0;
            if (!enb) kb = ka;
        }
        const int ita = (ha ? PS : 0) + GTOP[ka], iba = (ha ? PS : 0) + GBTM[ka];
        const int itb = (hb ? PS : 0) + GTOP[kb], ibb = (hb ? PS : 0) + GBTM[kb];
        const qctr_t cka = ctr[ha][ka], ckb = ctr[hb][kb];
        const int wa = ((ha ? NQ5 : 0) + KWORD[ka]) * NG + g;
        const int wb = ((hb ? NQ5 : 0) + KWORD[kb]) * NG + g;
        for (int l = 0; l < NLANE; l++) {
#pragma HLS UNROLL
            const q_t qka = angleOf(qa[l][wa], KPLACE[ka], b, cka), qkb = angleOf(qa[l][wb], KPLACE[kb], b, ckb);
            givens2(v[l][g * NB + b], ita, iba, cospi(qka), sinpi(qka), itb, ibb, cospi(qkb), sinpi(qkb),
                    enb, transposed, l < nc);
        }
        if (b == NB - 1) {
            b = 0;
            if (g == NG - 1) {
                g = 0;
                st++;
            } else {
                g++;
            }
        } else {
            b++;
        }
    }
}

// The angles of stage s from the estimator, one row of the NB blocks of a
// group per cycle, put together NQR rows to a word: the words of a group
// (in the order of qmem) go to qmem for the synthesis and to the rotation.
// In the synthesis the words of the stage are read from qmem. The angles
// of terminated blocks are zero (their rotation leaves the sign flips, -I)
#if QMEM_DDR
// in DDR: one burst of the words of a stage, instead of a burst per group
// that waited for its write response
#define QMEM_PARAM hls::burst_maxi<qword_t> qmem
#else
#define QMEM_PARAM qword_t qmem[NQMEM]
#endif
void collectAngles(hls::stream<arow_t> &angles, const float prm[NPRM], int s, bool synth, int rTop,
                   QMEM_PARAM, hls::stream<qword_t> &qwords)
{
    if (synth) {
        const int base = qgAddr(s, 0), n = NCOLS * NG * qgWords(s);
#if QMEM_DDR
        qmem.read_request(base, n);
#endif
    stored_angles:
        for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NCOLS * NG * 2 * NQ5
#if QMEM_DDR
            qwords.write(qmem.read());
#else
            qwords.write(qmem[base + i]);
#endif
        }
        return;
    }
    const int nA = NAK[s];
    qctr_t ctr[2][NROT];
    loadCenters(prm, s, ctr[0], ctr[1]);
    const int nw = qgWords(s), w0 = (s == 0) ? 0 : NQ5;
    qword_t qg[2 * NQ5];                  // the words of a group (W, then U)
#if QMEM_DDR
    qmem.write_request(qgAddr(s, 0), NCOLS * NG * nw);
#endif
groups:
    for (int grp = 0, tc = 0, tg = 0; grp < NCOLS * NG; grp++) {
        bool zero[NB];                    // the terminated blocks of the group (column tc, group tg of it)
#pragma HLS ARRAY_PARTITION variable = zero type = complete
        for (int b = 0; b < NB; b++) {
#pragma HLS UNROLL
            zero[b] = TERMINATION && terminated(s, tc, tg * NB + b, rTop);
        }
        if (tg == NG - 1) { tg = 0; tc++; } else { tg++; }
        // The rows go in at the top of a word and down one place per
        // row, so that a word is complete after its last place (the
        // leading zero angles of W: the first word, the first places
        // of the second, as acc starts from zero)
        qg[0] = 0;
        ap_uint<NQB * NB * NQR> acc = 0;
        bool toW = (s == 0);
        int i = toW ? (NZ0 + NQPAD) % NQR : NQPAD, w = toW ? (NZ0 + NQPAD) / NQR : 0;
    read_angles:
        for (int a = 0; a < nA; a++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 49
            const arow_t z = angles.read();
            const int k = w * NQR + i - NQPAD;
            const qctr_t ck = ctr[toW ? 0 : 1][k];
            ap_uint<NQB * NB> row;
            for (int b = 0; b < NB; b++) row.range(NQB * b + NQB - 1, NQB * b) = zero[b] ? ap_uint<NQB>(0) : encodeAngle(toAngle(z.v[b]), ck);
            acc = (acc >> (NQB * NB)) | (ap_uint<NQB * NB * NQR>(row) << (NQB * NB * (NQR - 1)));
            if (i == NQR - 1) {
                qg[(toW ? 0 : NQ5) + w] = acc;
                acc = 0;
            }
            if (i == NQR - 1 && toW && w == NQ5 - 1) {   // W done: U from its first angle
                toW = false;
                i = NQPAD;
                w = 0;
            } else if (i == NQR - 1) {
                i = 0;
                w++;
            } else {
                i++;
            }
        }
        const int qbase = qgAddr(s, grp);
    store_angles:
        for (int j = 0; j < nw; j++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 2 * NQ5
            const qword_t q = qg[w0 + j];
#if QMEM_DDR
            qmem.write(q);
#else
            qmem[qbase + j] = q;
#endif
            qwords.write(q);
        }
    }
#if QMEM_DDR
    qmem.write_response();
#endif
}

// Rotations of the blocks of the band by the angles of stage s (rotateTile,
// NLANE columns at a time; the words of the angles from collectAngles).
// Analysis: then the sign flips (mus), and in the last stage the
// coefficient mask (the outputs but channel PS are zero as the mask would
// make them). Synthesis (synth): the sign flips, then the transposed
// rotations (s = 0: the final rotation, W and U)
void rotate(hls::stream<qword_t> &qwords, hls::stream<blk_t> &blocks, const float prm[NPRM], int s,
            bool synth, half_t YL[NBLK], half_t YH[NBLK])
{
    bool negIn[NDEC], negOut[NDEC], drop[NDEC];
#pragma HLS ARRAY_PARTITION variable = negIn type = complete
#pragma HLS ARRAY_PARTITION variable = negOut type = complete
#pragma HLS ARRAY_PARTITION variable = drop type = complete
    for (int j = 0; j < PA; j++) {
        const bool aW = prm[P_V0W + j] < 0, aU = ((s == 0) ? prm[P_V0U + j] : prm[P_MUS + (s - 1) * PA + j]) < 0;
        const bool sW = prm[P_V0TW + j] < 0, sU = ((s == 0) ? prm[P_V0TU + j] : prm[P_SYNMUS + (s - 1) * PA + j]) < 0;
        negOut[j] = !synth && s == 0 && aW;
        negOut[PS + j] = !synth && aU;
        negIn[j] = synth && s == 0 && sW;
        negIn[PS + j] = synth && sU;
    }
    for (int j = 0; j < NDEC; j++) drop[j] = !synth && (s == NSTAGES) && prm[P_MASK + j] == 0.0f;
    const bool zeroU = !synth && (s == NSTAGES);
    qctr_t ctr[2][NROT];
    loadCenters(prm, s, ctr[0], ctr[1]);
    qword_t qa[NLANE][2 * NQ5 * NG];      // the angles of the groups of a column, as in qmem
#pragma HLS ARRAY_PARTITION variable = qa type = complete dim = 1
    coef_t v[NLANE][SUBROWS][NDEC];
#pragma HLS ARRAY_PARTITION variable = v type = complete dim = 1
#pragma HLS ARRAY_PARTITION variable = v type = complete dim = 3
    const int nw = qgWords(s), w0 = (s == 0) ? 0 : NQ5;
    // The writes of a tile go with the reads of the next one, block by block
    // in place (a block is written out before the block of the next tile
    // takes its place), and the words of the next tile come at the same
    // time: a round of max(SUBROWS, NG nw) cycles per column, and one more
    // round for the writes of the last tile
    const int nstep = (NG * nw > SUBROWS) ? NG * nw : SUBROWS;
    int ncPrev = 0;
tiles:
    for (int c0 = 0; c0 < NCOLS + NLANE; c0 += NLANE) {
        const int nc = (c0 >= NCOLS) ? 0 : ((NCOLS - c0 < NLANE) ? NCOLS - c0 : NLANE);
        const int nl = (nc > ncPrev) ? nc : ncPrev;
        // whether a cycle writes, reads a block or a word: flags of the
        // previous cycle, so that the reads of the streams do not wait for
        // the comparisons of the counters
        int l = 0, r = 0, g = 0, w = 0;
        bool wl = ncPrev > 0, rl = nc > 0, rb = true, rw = true;
        // a word goes to qa one cycle after its read (the read does not
        // wait for the store)
        qword_t qp = 0;
        int qpl = 0, qpa = 0;
        bool qpv = false;
    swap:
        for (int i = 0; i < nl * nstep; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NLANE * NG * 2 * NQ5
#pragma HLS DEPENDENCE variable = v type = inter false
#pragma HLS DEPENDENCE variable = qa type = inter false
            if (rb && wl) {
                blk_t o;
                for (int j = 0; j < PA; j++) {
                    o.v[j] = flip(negOut[j], v[l][r][j]);
                    if (zeroU && j > 0) {
                        o.v[PS + j] = 0;
                    } else {
                        o.v[PS + j] = flip(negOut[PS + j], v[l][r][PS + j]);
                    }
                }
                for (int j = 0; j < NDEC; j++) {
                    if (drop[j]) o.v[j] = 0;
                }
                st(YL, YH, (c0 - NLANE + l) * SUBROWS + r, o);
            }
            if (rb && rl) {
                const blk_t y = blocks.read();
                for (int j = 0; j < NDEC; j++) v[l][r][j] = flip(negIn[j], y.v[j]);
            }
            if (qpv) qa[qpl][qpa] = qp;
            qpv = rw && rl;
            if (qpv) {
                qp = qwords.read();
                qpl = l;
                qpa = (w0 + w) * NG + g;
                if (w == nw - 1) {
                    w = 0;
                    g++;
                } else {
                    w++;
                }
            }
            if (r == nstep - 1) {
                r = 0;
                l++;
                g = 0;
                w = 0;
                rb = true;
                rw = true;
                wl = l < ncPrev;
                rl = l < nc;
            } else {
                r++;
                if (r == SUBROWS) rb = false;
                if (r == NG * nw) rw = false;
            }
        }
        if (qpv) qa[qpl][qpa] = qp;
        if (nc > 0) rotateTile(v, qa, ctr, s, nc, synth);
        ncPrev = nc;
    }
}

// One stage of the analysis (features -> estimator -> angle words ->
// rotations) or of the synthesis (synth: the blocks and the stored angle
// words -> transposed rotations; the estimator idles), as a dataflow. prm
// and prm2 are two copies of the small parameters (the tasks cannot share
// a memory)
void stage(const half_t YinL[NBLK], const half_t YinH[NBLK], half_t YoutL[NBLK], half_t YoutH[NBLK], const float prm[NPRM], const float prm2[NPRM],
           const wraw_t *wmem, const braw_t *bmem, const float *lnmem,
           QMEM_PARAM, int s, bool synth, bool load, int rTop, int rBot)
{
#pragma HLS DATAFLOW
    hls::stream<row_t, FIFO> features;
    hls::stream<arow_t, NG * NAMAX> angles;   // a column of angles
    // the words of the angles of a tile, so that the estimator goes on
    // while the rotation works on the previous tile
    hls::stream<qword_t, NLANE * NG * 2 * NQ5 + 8> qwords;
    // the blocks of the groups that the estimator holds, of two columns,
    // and of those that arrive during the rotations of a tile
    hls::stream<blk_t, (2 * NG + 48) * NB> blocks;
    gather(YinL, YinH, s, synth, rTop, rBot, features, blocks);
    est_engine(features, angles, wmem, bmem, lnmem, s, synth ? 0 : NCOLS * NG, load);
    collectAngles(angles, prm2, s, synth, rTop, qmem, qwords);
    rotate(qwords, blocks, prm, s, synth, YoutL, YoutH);
}

} // namespace bdf

//---------------------------------------------------------------------------
extern "C" void salsun2d_band_df(hls::burst_maxi<bdf::px2_t> src, const float *prm, const estdf::wraw_t *wmem,
                                 const estdf::braw_t *bmem, const float *lnmem,
                                 const float *stats_in, bdf::px2_t *dst, float *stats_out,
#if QMEM_DDR
                                 hls::burst_maxi<bdf::qword_t> qmem,
#endif
                                 int first_band, int num_bands)
{
    // src on a bundle of its own: with dst (writes widened to 128 bits) the
    // port was 128 bits wide, the float reads one per beat in bursts of 16
    // with one burst in flight (about 13 cycles per pixel). The buffer holds
    // the runs of two columns (requested ahead, blockDct)
#pragma HLS INTERFACE m_axi port = src offset = slave bundle = gmem5 depth = SZY * SZX / 2 max_read_burst_length = 64 num_read_outstanding = 64
#pragma HLS INTERFACE m_axi port = dst offset = slave bundle = gmem0 depth = SZY * SZX / 2
#pragma HLS INTERFACE m_axi port = prm offset = slave bundle = gmem1 depth = bdf::NPRM
#pragma HLS INTERFACE m_axi port = stats_in offset = slave bundle = gmem1 depth = 2 * bdf::NSTATS
#pragma HLS INTERFACE m_axi port = stats_out offset = slave bundle = gmem1 depth = 2 * bdf::NSTATS
#pragma HLS INTERFACE m_axi port = wmem offset = slave bundle = gmem2 depth = estdf::NWORDS
#pragma HLS INTERFACE m_axi port = bmem offset = slave bundle = gmem3 depth = estdf::NBIAS
#pragma HLS INTERFACE m_axi port = lnmem offset = slave bundle = gmem3 depth = 2 * estdf::NLN
    using namespace bdf;
    // The coefficients of the band, column by column, in two buffers of two
    // ports (URAM), each in two banks of half a block (8 coefficients) per
    // word. (Five banks by row with block-wide multiplexers on every access
    // congested the routing, and so did one bank of 512 bits.)
    static half_t AL[NBLK], AH[NBLK], BL[NBLK], BH[NBLK];
#pragma HLS AGGREGATE variable = AL
#pragma HLS AGGREGATE variable = AH
#pragma HLS AGGREGATE variable = BL
#pragma HLS AGGREGATE variable = BH
#pragma HLS BIND_STORAGE variable = AL type = ram_t2p impl = uram
#pragma HLS BIND_STORAGE variable = AH type = ram_t2p impl = uram
#pragma HLS BIND_STORAGE variable = BL type = ram_t2p impl = uram
#pragma HLS BIND_STORAGE variable = BH type = ram_t2p impl = uram
#pragma HLS ALLOCATION function instances = stage limit = 1
#pragma HLS ALLOCATION function instances = atomExtension limit = 1
#pragma HLS ALLOCATION function instances = idctAndDct limit = 1
    // the angles of the band for the synthesis, written by the analysis: in
    // URAM, or in DDR (QMEM_DDR; the URAM of a unit then fits SLR1 too)
#if QMEM_DDR
#pragma HLS INTERFACE m_axi port = qmem offset = slave bundle = gmem4 depth = bdf::NQMEM
#else
    static qword_t qmem[NQMEM];
#pragma HLS BIND_STORAGE variable = qmem type = ram_t2p impl = uram latency = 3
#endif
    // the small parameters, read once (the tasks of a dataflow region
    // cannot share their memory interface)
    float prmL[NPRM], prmL2[NPRM];
    for (int i = 0; i < NPRM; i++) {
#pragma HLS PIPELINE II = 1
        const float p = prm[i];
        prmL[i] = p;
        prmL2[i] = p;
    }
    bool load = true;                          // the estimator parameters, once per call
    // The bands of the call, and one step more: the DCT of a band (to A)
    // runs with the inverse DCT of the previous one (from B)
    const int kEnd = (first_band + num_bands < NBANDS) ? first_band + num_bands : NBANDS;
    int rPrev = 0;
bands:
    for (int k = first_band; k <= kEnd; k++) {
#pragma HLS LOOP_TRIPCOUNT max = NBANDS + 1
        int r0 = k * BAND;
        if (r0 + BAND > NROWS) r0 = NROWS - BAND;          // move the last band up
        const bool last = (k == kEnd);
        idctAndDct(src, dst, prmL, prmL2, BL, BH, AL, AH, rPrev, r0, k > first_band, !last);
        rPrev = r0;
        if (last) break;
        // the rows of the band with halo that are the first and the last of
        // the frame (SUBROWS or more: not in the band; boundary termination)
        const int rowT = TERMINATION ? wrap(HALO - r0, NROWS) : 0;
        const int rowB = TERMINATION ? wrap(rowT - 1, NROWS) : 0;
        // The stages of the analysis (0 to NSTAGES), then of the synthesis
        // (NSTAGES to 0), all from A to B with the same rotation units,
        // after the atom extension from B to A (but before the first; a
        // copy before the first stage of the synthesis)
    stages:
        for (int it = 0; it < 2 * (NSTAGES + 1); it++) {
            const bool synth = it > NSTAGES;
            const int s = synth ? 2 * NSTAGES + 1 - it : it;
            int sv = 0, sh = 0, target = 0;
            if (!synth && s > 0) {
                sv = SHIFT[s - 1][0]; sh = SHIFT[s - 1][1]; target = TARGET[s - 1];
            } else if (synth && s < NSTAGES) {
                sv = SYNSHIFT[s][0]; sh = SYNSHIFT[s][1]; target = SYNTARGET[s];
            }
            if (it > 0) atomExtension(BL, BH, AL, AH, sv, sh, target, target == (synth ? 2 : 1));
            stage(AL, AH, BL, BH, prmL, prmL2, wmem, bmem, lnmem, qmem, s, synth, load, rowT, rowB);
            load = false;
        }
    }
    // the estimators take no statistics of the frame: stats_in is not read,
    // and stats_out is cleared (ports kept for the host programs)
    for (int i = 0; i < 2 * NSTATS; i++) {
#pragma HLS PIPELINE II = 1
        stats_out[i] = 0.0f;
    }
}
