// est_fl.cpp: see est_fl.h (from est_df.cpp)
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
#include "est_fl.h"

#include <hls_math.h>

#include "act_table.h"

namespace estdf_fl {
using namespace estdf;
// The estimator with a stage per group (est_df.cpp takes one per call): the
// number of the estimator of every group comes in a stream (tags), so that
// the groups of different stages follow each other in the pipeline without
// emptying it. Every task gets the tags in a stream of its own.

// Sizes and parameter offsets of estimator k (a small table, no division):
// vec is the offset of the LayerNorm parameters (features in order), w1,
// w2, wo and b1, b2, bo those of the layers FC1, FC2 and FCO in their banks; ngf and ngh are
// the groups of P inputs of the features and of the hidden units, np1,
// np2 and npo the cycles of a pass of the layers
struct est_dims_t {
    int nF, nH, nA, ngf, ngh, np1, np2, npo, vec, w1, w2, wo, b1, b2, bo;
};
est_dims_t dims(int k)
{
    // constant tables of the sizes and offsets (estimators 1..4 alike)
    constexpr int VEC1 = vecOffset(1), NF1 = NFK[1], NH1 = NHK[1], NA1 = NAK[1];
    constexpr int W1[3] = {bankWordOffset(FC1, OPAR_R, 1), bankWordOffset(FC2, OPAR_R, 1),
                           bankWordOffset(FCO, OPAR_O, 1)};
    constexpr int WK[3] = {bankWords(FC1, OPAR_R, 1), bankWords(FC2, OPAR_R, 1), bankWords(FCO, OPAR_O, 1)};
    constexpr int B1[3] = {bankRowOffset(FC1, OPAR_R, 1), bankRowOffset(FC2, OPAR_R, 1),
                           bankRowOffset(FCO, OPAR_O, 1)};
    constexpr int BK[3] = {bankRows(FC1, OPAR_R, 1), bankRows(FC2, OPAR_R, 1), bankRows(FCO, OPAR_O, 1)};
    est_dims_t d;
    if (k == 0) {
        d.nF = NFK[0]; d.nH = NHK[0]; d.nA = NAK[0];
        d.ngf = words(NFK[0]); d.ngh = words(NHK[0]);
        d.np1 = passLenK(FC1, OPAR_R, 0); d.np2 = passLenK(FC2, OPAR_R, 0); d.npo = passLenK(FCO, OPAR_O, 0);
        d.vec = 0;
        d.w1 = 0; d.w2 = 0; d.wo = 0; d.b1 = 0; d.b2 = 0; d.bo = 0;
    } else {
        d.nF = NF1; d.nH = NH1; d.nA = NA1;
        d.ngf = words(NF1); d.ngh = words(NH1);
        d.np1 = passLenK(FC1, OPAR_R, 1); d.np2 = passLenK(FC2, OPAR_R, 1); d.npo = passLenK(FCO, OPAR_O, 1);
        d.vec = VEC1 + (k - 1) * NF1;
        d.w1 = W1[FC1] + (k - 1) * WK[FC1]; d.b1 = B1[FC1] + (k - 1) * BK[FC1];
        d.w2 = W1[FC2] + (k - 1) * WK[FC2]; d.b2 = B1[FC2] + (k - 1) * BK[FC2];
        d.wo = W1[FCO] + (k - 1) * WK[FCO]; d.bo = B1[FCO] + (k - 1) * BK[FCO];
    }
    return d;
}

// The sizes and offsets of one FC layer
struct fc_dims_t {
    ap_uint<8> nIn;
    ap_uint<4> ngi;
    ap_uint<8> nOut;
    ap_uint<8> npass;
    ap_uint<14> woff;
    ap_uint<10> boff;
    bool one;                   // ngi is 1
    ap_uint<8> npre;            // npass - 3
};
template <int KIND>
fc_dims_t fcDims(tag_t k)
{
#pragma HLS INLINE
    const est_dims_t d = dims(k);
    if (KIND == FC1) return fc_dims_t{d.nF, d.ngf, d.nH, d.np1, d.w1, d.b1, k == 0 ? words(NFK[0]) == 1 : words(NFK[1]) == 1,
                                      k == 0 ? passLenK(FC1, OPAR_R, 0) - 3 : passLenK(FC1, OPAR_R, 1) - 3};
    if (KIND == FC2) return fc_dims_t{d.nH, d.ngh, d.nF, d.np2, d.w2, d.b2, k == 0 ? words(NHK[0]) == 1 : words(NHK[1]) == 1,
                                      k == 0 ? passLenK(FC2, OPAR_R, 0) - 3 : passLenK(FC2, OPAR_R, 1) - 3};
    return fc_dims_t{d.nF, d.ngf, d.nA, d.npo, d.wo, d.bo, k == 0 ? words(NFK[0]) == 1 : words(NFK[1]) == 1,
                     k == 0 ? passLenK(FCO, OPAR_O, 0) - 3 : passLenK(FCO, OPAR_O, 1) - 3};
}

int nFeatures(tag_t k) { return k == 0 ? NFK[0] : NFK[1]; }
int nHidden(tag_t k) { return k == 0 ? NHK[0] : NHK[1]; }
constexpr int SECOND = 255;
int nAngles(tag_t k) { return k == 0 ? NAK[0] : NAK[1]; }

// The tags to all tasks
constexpr int NTASK = 7 * NRES + 6;
void tagsToTasks(hls::stream<ctag_t> &tags, hls::stream<ctag_t, 32> t[NTASK])
{
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1 style = flp
        const ctag_t k = tags.read();
        go = !k[3];
        for (int i = 0; i < NTASK; i++) {
#pragma HLS UNROLL
            t[i].write(k);
        }
    }
}

// Fully connected layer of estimator k, output stationary over the NB
// lanes: for each group of P inputs, every cycle adds P products to OPAR
// outputs of all NB blocks. The weights and biases are in OPAR banks
// (output o in bank o % OPAR, see est_df.h), one read of each per cycle.
// The inputs of the next group of P are read during the first P cycles of
// a pass over the outputs, those of the first group of P of the next
// group of blocks during the last pass, so the groups of inputs and of
// blocks are one pipeline. The rows of a group of blocks go to a FIFO per
// bank in the last pass, and on one per cycle (send_rows). A
// pass has npass cycles: ceil(nOut / OPAR), or more to cover the reading
// of P inputs and, over the ngi passes, the sending of nOut rows (passLen,
// est_df.h). ID makes each call site its own function, with its own
// static parameter memory (kept between calls); KIND: the layer (FC1, FC2
// or FCO, which gives its sizes, est_df.h). woff and boff are the offsets
// of estimator k in the banks of weights (words) and of biases (rows).
template <int ID, int KIND, int OPAR>
void fc(hls::stream<row_t> &in, hls::stream<arow_t> out[OPAR], hls::stream<wword_t> &wload,
        hls::stream<acc_t> &bload, hls::stream<ctag_t> &tags, bool load)
{
    constexpr int NOUTMAX = nOutK(KIND, 0);
    constexpr int NJ = passLenMax(KIND, OPAR);
    constexpr int NWQ = bankWordOffset(KIND, OPAR, NEST);
    constexpr int NBQ = bankRowOffset(KIND, OPAR, NEST);
    static wword_t W[OPAR][NWQ];        // weights of this layer, on chip (kept between calls)
    static acc_t B[OPAR][NBQ];
#pragma HLS AGGREGATE variable = W
#pragma HLS ARRAY_PARTITION variable = W type = complete dim = 1
#pragma HLS ARRAY_PARTITION variable = B type = complete dim = 1
#ifdef EST_W_BRAM                    // block RAM instead of URAM (also the skip FIFOs)
#pragma HLS BIND_STORAGE variable = W type = ram_s2p impl = bram latency = 2
#else
#pragma HLS BIND_STORAGE variable = W type = ram_s2p impl = uram
#endif
#pragma HLS BIND_STORAGE variable = B type = ram_s2p
    if (load) {                         // rows in order, the words of a row in order
    load_w:
        for (int k = 0, base = 0; k < NEST; k++) {
            const int no = nOutK(KIND, k), ng = words(nInK(KIND, k));
            int q = 0, r = base, g = 0;
        load_w_k:
            for (int t = 0; t < no * ng; t++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NFMAX * words(NFMAX)
                W[q][r + g] = wload.read();
                if (g == ng - 1) {
                    g = 0;
                    if (q == OPAR - 1) {
                        q = 0;
                        r += ng;
                    } else {
                        q++;
                    }
                } else {
                    g++;
                }
            }
            base += (no + OPAR - 1) / OPAR * ng;
        }
    load_b:
        for (int k = 0, base = 0; k < NEST; k++) {
            const int no = nOutK(KIND, k);
            int q = 0, r = base;
        load_b_k:
            for (int o = 0; o < no; o++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = NFMAX
                B[q][r] = bload.read();
                if (q == OPAR - 1) {
                    q = 0;
                    r++;
                } else {
                    q++;
                }
            }
            base += (no + OPAR - 1) / OPAR;
        }
    }
    arow_t Z[OPAR][NJ];                 // partial sums: output OPAR j + q in Z[q][j]
#pragma HLS AGGREGATE variable = Z
#pragma HLS ARRAY_PARTITION variable = Z type = complete dim = 1
    sig_t xr[P][NB], xn[P][NB];
#pragma HLS ARRAY_PARTITION variable = xr type = complete dim = 0
#pragma HLS ARRAY_PARTITION variable = xn type = complete dim = 0
    // Runs of groups: a run goes on while the tag of the next group is there
    // when the last pass of a group starts. If it is not, the next group
    // may wait for the results of this one (they come back through the
    // rotations), so the pass takes no inputs, and the run ends
    bool end = false;                   // after the last group of all
runs:
    while (!end) {
#pragma HLS LOOP_TRIPCOUNT max = 4
    const ctag_t k0 = tags.read();
    tag_t kn = k0;
    bool endc = k0[3], endn = false;    // whether this group, and the next, is the last of all
    fc_dims_t c = fcDims<KIND>(kn), cn = c;     // of this group of blocks, and of the next
    row_t rq;
first:
    for (int p = 0; p <= P; p++) {      // the first inputs of the first group of blocks (P <= nIn)
#pragma HLS PIPELINE II = 1
        // (by way of a register next to the memory of the stream)
        if (p > 0)
            for (int b = 0; b < NB; b++) xr[p - 1][b] = rq.v[b];
        if (p < P) rq = in.read();
    }
    // One loop over all groups, whose lengths differ. The conditions are
    // flags, computed a cycle ahead (every pass has P cycles or more)
    bool go = true, more = false;       // (more: the next group is there, known in the last pass)
    bool last2 = false;                 // whether the next pass is the last
    bool jend = false, jpre = false;    // the last cycle of a pass, and the one before
    bool rdtag = c.one && !endc, lookup = false;   // read the stage of the next group; its sizes
    ap_uint<4> gi = 0;
    ap_uint<8> j = 0;
    ap_uint<9> inext = P;                       // next input of this group to read
    ap_uint<14> wrow = c.woff;                  // first word of row j of the banks
    bool lastf = c.one, inmore = P < c.nIn, jlow = true;
mac:
    while (go) {
#pragma HLS PIPELINE II = 1
        // A partial sum is read again a pass (24 cycles or more) after its
        // write. A shorter distance makes the tool read it just before the
        // sum, not at the start of the pipeline, and carry nothing
#pragma HLS DEPENDENCE variable = Z type = inter direction = RAW distance = 4 true
#pragma HLS LOOP_TRIPCOUNT max = 438 * 34
        const bool last = lastf, l2 = last2;
        last2 = gi + 2 == c.ngi;                // (gi, too)
        if (lookup) cn = fcDims<KIND>(kn);
        lookup = rdtag;
        if (rdtag) {
            ctag_t q;
            more = tags.read_nb(q);
            if (more) { kn = q; endn = q[3]; }
        }
        rdtag = false;
        if (jlow && (!last || more)) {          // inputs of the next group of P
            row_t r;
            if (last || inmore) {               // (P <= nIn: all of the first P are read)
                r = in.read();
            } else {
                for (int b = 0; b < NB; b++) r.v[b] = 0;
            }
            for (int b = 0; b < NB; b++) xn[j][b] = r.v[b];
            inext++;
            inmore = inext < c.nIn;
        }
        for (int q = 0; q < OPAR; q++) {
            const bool valid = OPAR * j + q < c.nOut;
            const wword_t wv = W[q][valid ? int(wrow + gi) : 0];
            const arow_t zo = Z[q][j];
            arow_t zn;
            for (int b = 0; b < NB; b++) {
                // the products as one chain of multiply-adds (DSP cascade,
                // no adder tree in the fabric); exact, so the order is free
#pragma HLS EXPRESSION_BALANCE off
                acc_t s = wv.w[0] * xr[0][b];
                for (int p = 1; p < P; p++) {
                    s += wv.w[p] * xr[p][b];
                }
                zn.v[b] = s + ((gi == 0) ? B[q][valid ? int(c.boff + j) : 0] : zo.v[b]);
            }
            if (valid) Z[q][j] = zn;
            if (last && valid) out[q].write(zn);
        }
        if (jend) {
            for (int p = 0; p < P; p++)
                for (int b = 0; b < NB; b++) xr[p][b] = xn[p][b];
            j = 0;
            jend = false;
            jpre = false;
            jlow = true;
            if (last) {                         // on to the next group of blocks
                const bool more0 = more;
                go = more;
                end = endc;
                more = false;
                rdtag = cn.one && !endn && more0;
                endc = endn;
                c = cn;
                gi = 0;
                inext = P;
                inmore = P < cn.nIn;
                lastf = cn.one;
                wrow = cn.woff;
            } else {
                lastf = l2;
                rdtag = l2 && !endc;
                gi++;
                wrow = c.woff;
            }
        } else {
            jend = jpre;
            jpre = j == c.npre;
            j++;
            jlow = j < P;
            wrow += c.ngi;
        }
    }
    }
}

// The finished rows of an FC layer, OPAR per cycle in its last pass, one
// per cycle in order: row o from FIFO o % OPAR
template <int ID, int KIND, int OPAR>
void send_rows(hls::stream<arow_t> in[OPAR], hls::stream<arow_t> &out, hls::stream<ctag_t> &tags)
{
    tag_t k = 0;
    bool lst = false;                           // the last group of all
    ap_uint<8> left = 0;                        // rows of this group left (as ln_sums)
    ap_uint<2> q = 0;
rows:
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1 style = flp
#pragma HLS LOOP_TRIPCOUNT max = 438 * 34
        const bool firstRow = left == 0, secondRow = left == SECOND, lastRow = left == 1;
        const tag_t kr = k;
        if (firstRow) { const ctag_t q = tags.read(); k = q; lst = q[3]; }
        left = firstRow ? ap_uint<8>(SECOND) : secondRow ? ap_uint<8>((kr == 0 ? nOutK(KIND, 0) : nOutK(KIND, 1)) - 2)
                                                         : ap_uint<8>(left - 1);
        const ap_uint<2> qr = firstRow ? ap_uint<2>(0) : q;
        out.write(in[qr].read());
        q = qr == OPAR - 1 ? ap_uint<2>(0) : ap_uint<2>(qr + 1);
        if (lastRow) if (lst) go = false;
    }
}

// LayerNorm over the nF features of each block, as three tasks so that the
// groups of blocks overlap: the exact sums in fixed point (ln_sums, which
// keeps the rows for the normalization), the mean and the reciprocal
// standard deviation of each block in single precision (ln_scale), the
// normalization in fixed point (ln_norm; est_df.h)
struct lnsum_t {
    acc_t s1[NB];
    sq_t s2[NB];
};
struct lnms_t {
    lnm_t mean[NB];
    lnr_t rs[NB];
};
// The row loops count the groups and the rows left (below 2^16 and 250; the
// counter is SECOND at the second row, where it is set from the stage read
// at the first: a short path from the stream of the stages) and take the first and the last row from
// the counter in the same cycle. Flags computed a row ahead were lost in the
// circuit (not in C) when the input paused just before the last row
void ln_sums(hls::stream<row_t> &in, hls::stream<row_t> &keep, hls::stream<lnsum_t> &sums,
             hls::stream<ctag_t> &tags)
{
    // one loop over the rows of all groups (a loop per group filled its
    // pipeline again for every group, about 10 cycles)
    lnsum_t s;
    tag_t k = 0;
    bool lst = false;                           // the last group of all
    ap_uint<8> left = 0;                        // rows of this group left (more than two rows)
sums:
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1 style = flp
#pragma HLS LOOP_TRIPCOUNT max = 438 * 34
        const bool firstRow = left == 0, secondRow = left == SECOND, lastRow = left == 1;
        const tag_t kr = k;
        if (firstRow) { const ctag_t q = tags.read(); k = q; lst = q[3]; }
        left = firstRow ? ap_uint<8>(SECOND) : secondRow ? ap_uint<8>(nFeatures(kr) - 2) : ap_uint<8>(left - 1);
        row_t r = in.read();
        keep.write(r);
        for (int b = 0; b < NB; b++) {
            s.s1[b] = (firstRow ? acc_t(0) : s.s1[b]) + r.v[b];
            s.s2[b] = (firstRow ? sq_t(0) : s.s2[b]) + r.v[b] * r.v[b];
        }
        if (lastRow) {
            sums.write(s);
            if (lst) go = false;
        }
    }
}
void ln_scale(hls::stream<lnsum_t> &sums, hls::stream<lnms_t> &ms, hls::stream<ctag_t> &tags)
{
    lnsum_t s;
    lnms_t m;
    ap_uint<8> nF = 1;
    bool lst = false;
    ap_uint<3> b = 0;
scale:
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1 style = frp
#pragma HLS LOOP_TRIPCOUNT max = 5 * 438
        if (b == 0) {
            s = sums.read();
            const ctag_t q = tags.read();
            nF = nFeatures(tag_t(q));
            lst = q[3];
        }
        const float mf = (float)s.s1[b] / (int)nF;
        float v = (float)s.s2[b] / (int)nF - mf * mf;
        v = v > 0.0f ? v : 0.0f;
        m.mean[b] = mf;
        m.rs[b] = 1.0f / hls::sqrt(v + LN_EPS);
        if (b == NB - 1) {
            ms.write(m);
            b = 0;
            if (lst) go = false;
        } else {
            b++;
        }
    }
}
void ln_norm(hls::stream<row_t> &keep, hls::stream<lnms_t> &ms, hls::stream<row_t> &out,
             hls::stream<lnpar_t> &lnload, hls::stream<ctag_t> &tags, bool load)
{
    static lnp_t gam[NVEC], bet[NVEC];  // kept between calls
    // (read through the output registers of the memories: straight into the DSPs was the longest path)
#pragma HLS BIND_STORAGE variable = gam type = ram_s2p impl = bram latency = 2
#pragma HLS BIND_STORAGE variable = bet type = ram_s2p impl = bram latency = 2
    if (load) {
    load:
        for (int i = 0; i < NVEC; i++) {
#pragma HLS PIPELINE II = 1
            const lnpar_t q = lnload.read();
            gam[i] = q.gamma;
            bet[i] = q.beta;
        }
    }
    // one loop over the rows of all groups (as ln_sums)
    lnms_t m;
    tag_t k = 0;
    bool lst = false;                           // the last group of all
    ap_uint<8> left = 0;                        // rows of this group left (more than two rows)
    ap_uint<8> i = 0;                           // place of the row in the group
normalize:
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1 style = flp
#pragma HLS LOOP_TRIPCOUNT max = 438 * 34
        const bool firstRow = left == 0, secondRow = left == SECOND, lastRow = left == 1;
        const tag_t kr = k;
        if (firstRow) {
            m = ms.read();
            const ctag_t q = tags.read(); k = q; lst = q[3];
        }
        left = firstRow ? ap_uint<8>(SECOND) : secondRow ? ap_uint<8>(nFeatures(kr) - 2) : ap_uint<8>(left - 1);
        if (firstRow) i = 0;
        const int poff = (k == 0) ? 0 : vecOffset(1) + ((int)k - 1) * NFK[1];
        {
            const lnp_t gg = gam[poff + i], be = bet[poff + i];
            const row_t x = keep.read();
            row_t r;
            for (int b = 0; b < NB; b++) {
                // d * rs is wider than a DSP (27 x 18), and built by Vivado
                // from two cascaded DSPs it was wrong on the card (bits from
                // 2^17 LSBs up counted twice), though not in simulation; in
                // LUTs it was right but left the 3-unit design unroutable.
                // So take the integer and fraction parts of rs apart: each
                // product fits one DSP, and as the split is at 16 bits, not
                // the cascade's 17, they cannot be merged into that again.
                const ap_fixed<25, 9> d = x.v[b] - m.mean[b];
                const ap_uint<10> rh = m.rs[b].range(25, 16);
                ap_ufixed<16, 0> rl;
                rl.range(15, 0) = m.rs[b].range(15, 0);
                const ap_fixed<35, 19> ph = d * rh;
                const ap_fixed<41, 9> pl = d * rl;
                const ap_fixed<51, 19> pr = ph + pl;
                const lnt_t t = pr;
                r.v[b] = t * gg + be;
            }
            out.write(r);
        }
        i++;
        if (lastRow) {
            if (lst) go = false;
        }
    }
}

// Value at z of a table of ACT_N points at x = -8 + i/64, interpolated
// linearly with a 16-bit fraction (the end values beyond -8 and 8)
template <typename T>
ap_fixed<48, 8> interpolate(const T *table, acc_t z)
{
    if (z >= 8) return table[ACT_N - 1];
    if (z <= -8) return table[0];
    const ap_ufixed<40, 11> u = (ap_ufixed<40, 11>)(z + 8) * 64;    // in [0, 1024)
    const ap_uint<10> i = u.range(38, 29);                           // integer part
    const ap_ufixed<16, 0> fr = (ap_ufixed<16, 0>)u;                 // fraction, truncated
    const T t0 = table[i], t1 = table[i + 1];
    const ap_fixed<48, 8> a = t0 + (ap_fixed<26, 4>)(t1 - t0) * fr;
    return a;
}

// tanh of the rows of an FC layer, NB lanes (one row per cycle), rounded
// to the signal format
void tanh_rows(hls::stream<arow_t> &in, hls::stream<row_t> &out, hls::stream<ctag_t> &tags)
{
    tag_t k = 0;
    bool lst = false;                           // the last group of all
    ap_uint<8> left = 0;                        // rows of this group left (more than two rows)
rows:
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1 style = flp
#pragma HLS LOOP_TRIPCOUNT max = 438 * 34
        const bool firstRow = left == 0, secondRow = left == SECOND, lastRow = left == 1;
        const tag_t kr = k;
        if (firstRow) { const ctag_t q = tags.read(); k = q; lst = q[3]; }
        left = firstRow ? ap_uint<8>(SECOND) : secondRow ? ap_uint<8>(nHidden(kr) - 2) : ap_uint<8>(left - 1);
        const arow_t z = in.read();
        row_t a;
        for (int b = 0; b < NB; b++) a.v[b] = (sig_t)interpolate(TANH_TABLE, z.v[b]);
        out.write(a);
        if (lastRow) {
            if (lst) go = false;
        }
    }
}

// Angles asin(tanh(z)) of the rows z of the output layer (radians,
// truncated to the accumulator format)
void angle_rows(hls::stream<arow_t> &in, hls::stream<arow_t> &out, hls::stream<ctag_t> &tags)
{
    tag_t k = 0;
    bool lst = false;                           // the last group of all
    ap_uint<8> left = 0;                        // rows of this group left (more than two rows)
rows:
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1 style = flp
#pragma HLS LOOP_TRIPCOUNT max = 438 * 34
        const bool firstRow = left == 0, secondRow = left == SECOND, lastRow = left == 1;
        const tag_t kr = k;
        if (firstRow) { const ctag_t q = tags.read(); k = q; lst = q[3]; }
        left = firstRow ? ap_uint<8>(SECOND) : secondRow ? ap_uint<8>(nAngles(kr) - 2) : ap_uint<8>(left - 1);
        const arow_t z = in.read();
        arow_t a;
        for (int b = 0; b < NB; b++) a.v[b] = (acc_t)interpolate(GD_TABLE, z.v[b]);
        out.write(a);
        if (lastRow) {
            if (lst) go = false;
        }
    }
}

// The rows of the input of a residual block, to its first FC layer and to
// its skip connection
void fork_rows(hls::stream<row_t> &in, hls::stream<row_t> &out, hls::stream<row_t> &skip, hls::stream<ctag_t> &tags)
{
    tag_t k = 0;
    bool lst = false;                           // the last group of all
    ap_uint<8> left = 0;                        // rows of this group left (more than two rows)
rows:
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1 style = flp
#pragma HLS LOOP_TRIPCOUNT max = 438 * 34
        const bool firstRow = left == 0, secondRow = left == SECOND, lastRow = left == 1;
        const tag_t kr = k;
        if (firstRow) { const ctag_t q = tags.read(); k = q; lst = q[3]; }
        left = firstRow ? ap_uint<8>(SECOND) : secondRow ? ap_uint<8>(nFeatures(kr) - 2) : ap_uint<8>(left - 1);
        const row_t r = in.read();
        out.write(r);
        skip.write(r);
        if (lastRow) {
            if (lst) go = false;
        }
    }
}

// Residual add: the block input (skip) plus the second FC layer, rounded
// to the signal format
void residual_add(hls::stream<arow_t> &z, hls::stream<row_t> &skip, hls::stream<row_t> &out, hls::stream<ctag_t> &tags)
{
    tag_t k = 0;
    bool lst = false;                           // the last group of all
    ap_uint<8> left = 0;                        // rows of this group left (more than two rows)
rows:
    for (bool go = true; go;) {
#pragma HLS PIPELINE II = 1 style = flp
#pragma HLS LOOP_TRIPCOUNT max = 438 * 34
        const bool firstRow = left == 0, secondRow = left == SECOND, lastRow = left == 1;
        const tag_t kr = k;
        if (firstRow) { const ctag_t q = tags.read(); k = q; lst = q[3]; }
        left = firstRow ? ap_uint<8>(SECOND) : secondRow ? ap_uint<8>(nFeatures(kr) - 2) : ap_uint<8>(left - 1);
        const arow_t zr = z.read();
        const row_t sr = skip.read();
        row_t r;
        for (int b = 0; b < NB; b++) {
            r.v[b] = (sig_t)(sr.v[b] + zr.v[b]);
        }
        out.write(r);
        if (lastRow) {
            if (lst) go = false;
        }
    }
}

// Distributes the parameters from memory to the tasks that keep them
wword_t toWord(wraw_t r, int h)          // part h of a host word
{
    wword_t w;
    for (int p = 0; p < P; p++) w.w[p].range(17, 0) = r.range(18 * (h * P + p) + 17, 18 * (h * P + p));
    return w;
}
acc_t toAcc(braw_t r)
{
    acc_t a;
    a.range(47, 0) = r.range(47, 0);
    return a;
}

void loader(const wraw_t *wmem, const braw_t *bmem, const float *lnmem,
            hls::stream<wword_t> w1s[NRES], hls::stream<wword_t> w2s[NRES], hls::stream<wword_t> &wos,
            hls::stream<acc_t> b1s[NRES], hls::stream<acc_t> b2s[NRES], hls::stream<acc_t> &bos,
            hls::stream<lnpar_t> &lns, bool load)
{
    if (!load) return;
    int kw = 0, kb = 0;
    for (int r = 0; r < NRES; r++) {
        for (int i = 0; i < W1WORDS; i++) {  // one host word, SPLIT on-chip words
#pragma HLS PIPELINE II = SPLIT
            const wraw_t raw = wmem[kw++];
            for (int h = 0; h < SPLIT; h++) w1s[r].write(toWord(raw, h));
        }
        for (int i = 0; i < W2WORDS; i++) {
#pragma HLS PIPELINE II = SPLIT
            const wraw_t raw = wmem[kw++];
            for (int h = 0; h < SPLIT; h++) w2s[r].write(toWord(raw, h));
        }
        for (int i = 0; i < NHALL; i++) {
#pragma HLS PIPELINE II = 1
            b1s[r].write(toAcc(bmem[kb++]));
        }
        for (int i = 0; i < NVEC; i++) {
#pragma HLS PIPELINE II = 1
            b2s[r].write(toAcc(bmem[kb++]));
        }
    }
    for (int i = 0; i < OUTWORDS; i++) {
#pragma HLS PIPELINE II = SPLIT
        const wraw_t raw = wmem[kw++];
        for (int h = 0; h < SPLIT; h++) wos.write(toWord(raw, h));
    }
    for (int i = 0; i < NAALL; i++) {
#pragma HLS PIPELINE II = 1
        bos.write(toAcc(bmem[kb++]));
    }
    for (int i = 0; i < NVEC; i++) {
#pragma HLS PIPELINE II = 1
        lns.write(lnpar_t{lnmem[2 * i], lnmem[2 * i + 1]});
    }
}

// One residual block: FC, tanh, FC, skip
#define RESBLOCK(R, FIN, FOUT)                                                                  \
    TASK(fork_rows(FIN, x##R, skip##R, t[7 * R + 3]))                                     \
    TASK(fc<2 * R, FC1, OPAR_R>(x##R, y1##R, w1s[R], b1s[R], t[7 * R + 4], load))         \
    TASK(send_rows<2 * R, FC1, OPAR_R>(y1##R, z1##R, t[7 * R + 5]))                       \
    TASK(tanh_rows(z1##R, a##R, t[7 * R + 6]))                                            \
    TASK(fc<2 * R + 1, FC2, OPAR_R>(a##R, y2##R, w2s[R], b2s[R], t[7 * R + 7], load))     \
    TASK(send_rows<2 * R + 1, FC2, OPAR_R>(y2##R, z2##R, t[7 * R + 8]))                   \
    TASK(residual_add(z2##R, skip##R, FOUT, t[7 * R + 9]))

// Estimators tags (one per group) on ngroups groups of NB blocks: rows of the state (times
// 2^LN_SCALE_BITS) in, angle rows out (estdf::NAK[k] per group). With
// load, the parameters of all estimators are first read from memory into
// the tasks, which keep them for later calls.
void est_engine(hls::stream<row_t> &features, hls::stream<arow_t> &angles, const wraw_t *wmem,
                const braw_t *bmem, const float *lnmem, hls::stream<ctag_t> &tags, bool load)
{
#pragma HLS DATAFLOW
    TASKS_BEGIN
    hls::stream<ctag_t, 32> t[NTASK];
    TASK(tagsToTasks(tags, t))
    hls::stream<wword_t, 4> w1s[NRES], w2s[NRES], wos;
    hls::stream<acc_t, 4> b1s[NRES], b2s[NRES], bos;
    hls::stream<lnpar_t, 4> lns;
    // the rows of a group wait in keep for its statistics (with those of the
    // next group arriving meanwhile)
    hls::stream<row_t, 256> keep;
    hls::stream<lnsum_t, 2> sums;
    hls::stream<lnms_t, 2> ms;
    hls::stream<row_t, FIFO> f0;
    // the streams of residual block R; groups wait in skip for their two FC
    // layers: about three groups (135 rows) in stage 0, more than 512 rows
    // at times (the same URAM up to 4096)
#define RESSTREAMS(R, FOUT)                        \
    hls::stream<row_t, FIFO> x##R, a##R, FOUT;     \
    hls::stream<arow_t, FIFO> z1##R, z2##R;        \
    hls::stream<arow_t, YDEPTH> y1##R[OPAR_R], y2##R[OPAR_R]; \
    hls::stream<row_t, 1024> skip##R;
    constexpr int YDEPTH = 128;                // finished rows of a bank: more than a group
    RESSTREAMS(0, f1)
#pragma HLS BIND_STORAGE variable = y10 type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = y20 type = fifo impl = lutram
#ifdef EST_W_BRAM
#pragma HLS BIND_STORAGE variable = skip0 type = fifo impl = bram
#else
#pragma HLS BIND_STORAGE variable = skip0 type = fifo impl = uram
#endif
#if EST_NRES > 1
    RESSTREAMS(1, f2)
#pragma HLS BIND_STORAGE variable = y11 type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = y21 type = fifo impl = lutram
#ifdef EST_W_BRAM
#pragma HLS BIND_STORAGE variable = skip1 type = fifo impl = bram
#else
#pragma HLS BIND_STORAGE variable = skip1 type = fifo impl = uram
#endif
#endif
#if EST_NRES > 2
    RESSTREAMS(2, f3)
#pragma HLS BIND_STORAGE variable = y12 type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = y22 type = fifo impl = lutram
#ifdef EST_W_BRAM
#pragma HLS BIND_STORAGE variable = skip2 type = fifo impl = bram
#else
#pragma HLS BIND_STORAGE variable = skip2 type = fifo impl = uram
#endif
#endif
#if EST_NRES > 3
    RESSTREAMS(3, f4)
#pragma HLS BIND_STORAGE variable = y13 type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = y23 type = fifo impl = lutram
#ifdef EST_W_BRAM
#pragma HLS BIND_STORAGE variable = skip3 type = fifo impl = bram
#else
#pragma HLS BIND_STORAGE variable = skip3 type = fifo impl = uram
#endif
#endif
#if EST_NRES > 4
    RESSTREAMS(4, f5)
#pragma HLS BIND_STORAGE variable = y14 type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = y24 type = fifo impl = lutram
#ifdef EST_W_BRAM
#pragma HLS BIND_STORAGE variable = skip4 type = fifo impl = bram
#else
#pragma HLS BIND_STORAGE variable = skip4 type = fifo impl = uram
#endif
#endif
    hls::stream<arow_t, FIFO> zo;
    hls::stream<arow_t, YDEPTH> yo[OPAR_O];
#pragma HLS BIND_STORAGE variable = yo type = fifo impl = lutram
    TASK(loader(wmem, bmem, lnmem, w1s, w2s, wos, b1s, b2s, bos, lns, load))
    TASK(ln_sums(features, keep, sums, t[0]))
    TASK(ln_scale(sums, ms, t[1]))
    TASK(ln_norm(keep, ms, f0, lns, t[2], load))
    RESBLOCK(0, f0, f1)
#define EST_LAST f1
#if EST_NRES > 1
    RESBLOCK(1, f1, f2)
#undef EST_LAST
#define EST_LAST f2
#endif
#if EST_NRES > 2
    RESBLOCK(2, f2, f3)
#undef EST_LAST
#define EST_LAST f3
#endif
#if EST_NRES > 3
    RESBLOCK(3, f3, f4)
#undef EST_LAST
#define EST_LAST f4
#endif
#if EST_NRES > 4
    RESBLOCK(4, f4, f5)
#undef EST_LAST
#define EST_LAST f5
#endif
    TASK(fc<2 * NRES, FCO, OPAR_O>(EST_LAST, yo, wos, bos, t[NTASK - 3], load))
    TASK(send_rows<2 * NRES, FCO, OPAR_O>(yo, zo, t[NTASK - 2]))
    TASK(angle_rows(zo, angles, t[NTASK - 1]))
    TASKS_END
}

} // namespace estdf_fl
