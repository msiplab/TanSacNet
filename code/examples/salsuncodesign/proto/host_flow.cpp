// host_flow.cpp: runs the units of flow_top (XRT, no MATLAB) on whole frames, each frame split into parts side by
// side, one part to a unit. Frames are line by line on both sides. A unit has two sets of frame buffers and three
// threads (load, run, store), so that the transfers overlap the kernel.
//
//   host_flow <xclbin> <dir> <fps> <frames> <LW> <units> <s>:<e>:<base> ...
//
//   fps  : 0: all frames are there at the start (the throughput); else a frame is there when its last line has arrived
//   LW   : block columns of the memory of a unit, as built (170 in build_flow3.sh)
//   parts: one per unit, output block columns s .. e-1 from a memory that starts at column base, a multiple of 5;
//          the 7 columns on both sides must be in it. Full HD: 0:162:0 162:318:155 318:480:310
//   dir  : size.txt, frames.bin, prm.bin, wmem.bin, bmem.bin, ln.bin (export_band_stream.m) and yref.bin (flow_ref.cpp)
//   FULL=1 in the environment: refuse parts that do not cover the frame; FIRSTCU=n: use the units from the n-th on
//
// Every output is compared with yref.bin: exit code 0 if all are equal bit by bit and nothing was written outside the
// parts, else 2.
//
// Build: g++ -O3 -march=native -std=c++17 -I/opt/xilinx/xrt/include host_flow.cpp -o host_flow
//        -L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid -pthread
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
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace {
using clk = std::chrono::steady_clock;
constexpr int M = 4, NB = 5, HALO = 7, P = 24;
template <class T> std::vector<T> rd(const std::string &file)
{
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot read " + file);
    std::vector<T> v((size_t)f.tellg() / sizeof(T)); f.seekg(0); f.read((char *)v.data(), v.size() * sizeof(T)); return v;
}
struct Times { double arrived, loaded, start, end, stored; };
struct Slot { xrt::bo x, y; };
struct Unit {
    xrt::kernel k; xrt::bo prm, w, b, ln; Slot slot[2]; int s, e, base;
    std::vector<Times> t; int loaded = 0, ran = 0, stored = 0; std::mutex m; std::condition_variable cv;
    void done(int &step) { { std::lock_guard<std::mutex> l(m); step++; } cv.notify_all(); }
    void waitFor(const int &step, int n) { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return step >= n; }); }
};
double med(std::vector<double> v) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; }
int run(int argc, char **a)
{
    if (argc < 8) { std::printf("usage: host_flow <xclbin> <dir> <fps> <frames> <LW> <units> <s>:<e>:<base> ...\n"); return 1; }
    const std::string dir = std::string(a[2]) + "/"; const double fps = atof(a[3]);
    const int nF = atoi(a[4]), LW = atoi(a[5]), nU = atoi(a[6]);
    int H = 0, W = 0, nD = 0; { std::ifstream f(dir + "size.txt"); if (!(f >> H >> W >> nD)) throw std::runtime_error("size.txt"); }
    const size_t N = (size_t)H * W; const int NC = W / M;
    if (nF < 1 || nU < 1 || argc != 7 + nU) throw std::runtime_error("one part per unit is needed");
    const auto x = rd<float>(dir + "frames.bin"), ref = rd<float>(dir + "yref.bin"), prm = rd<float>(dir + "prm.bin"), ln = rd<float>(dir + "ln.bin");
    const auto wd = rd<double>(dir + "wmem.bin"), bd = rd<double>(dir + "bmem.bin");
    if (x.size() != N * nD || ref.size() != x.size() || prm.size() != 368) throw std::runtime_error("size of the data");
    std::vector<uint64_t> words(wd.size() / P * 8, 0);
    for (size_t i = 0; i < wd.size(); i++) {
        const uint64_t raw = (uint64_t)std::llround(wd[i]) & 0x3FFFFu; const int bit = 18 * (int)(i % P), off = bit % 64;
        uint64_t *q = &words[i / P * 8 + bit / 64]; q[0] |= raw << off; if (off + 18 > 64) q[1] |= raw >> (64 - off);
    }
    std::vector<int64_t> bias(bd.size()); for (size_t i = 0; i < bd.size(); i++) bias[i] = std::llround(bd[i] * 134217728.0);

    std::vector<Unit> us(nU); int at = 0;
    for (int j = 0; j < nU; j++) {        // the parts: side by side; 7 columns around each in the memory of the unit
        Unit &u = us[j]; if (std::sscanf(a[7 + j], "%d:%d:%d", &u.s, &u.e, &u.base) != 3) throw std::runtime_error("part");
        const int lo = std::max(u.s - HALO, 0), hi = std::min(u.e + HALO, NC);
        if (u.s < 0 || u.e > NC || u.s >= u.e || u.base < 0 || u.base % NB || u.base > lo || hi > u.base + LW) throw std::runtime_error(std::string("invalid part ") + a[7 + j]);
        if (std::getenv("FULL") && u.s != at) throw std::runtime_error("the parts do not join"); at = u.e;
    }
    if (std::getenv("FULL") && at != NC) throw std::runtime_error("the parts do not cover the frame");
    xrt::device dev(0); xrt::xclbin xb{std::string(a[1])}; const auto id = dev.load_xclbin(xb);
    std::vector<std::string> cus;
    for (const auto &k : xb.get_kernels()) if (k.get_name() == "flow_top") for (const auto &c : k.get_cus()) { const std::string n = c.get_name(); cus.push_back(n.substr(n.rfind(':') + 1)); }
    std::sort(cus.begin(), cus.end());
    if ((int)cus.size() < nU) throw std::runtime_error("too few units in the xclbin");
    const int first = std::getenv("FIRSTCU") ? atoi(std::getenv("FIRSTCU")) : 0;      // to try the units one by one
    std::mt19937 rng(1); std::uniform_real_distribution<float> noise(-.5f, .5f);
    const float MARK = 99.f;
    for (int j = 0; j < nU; j++) {
        Unit &u = us[j]; u.k = xrt::kernel(dev, id, "flow_top:{" + cus.at(first + j) + "}"); u.t.resize(nF);
        auto mk = [&](int arg, const void *p, size_t n) { xrt::bo b(dev, n, u.k.group_id(arg)); std::memcpy(b.map(), p, n); b.sync(XCL_BO_SYNC_BO_TO_DEVICE); return b; };
        u.prm = mk(2, prm.data(), prm.size() * 4); u.w = mk(3, words.data(), words.size() * 8); u.b = mk(4, bias.data(), bias.size() * 8); u.ln = mk(5, ln.data(), ln.size() * 4);
        std::vector<float> q(N), r(N, MARK); for (float &v : q) v = noise(rng);      // noise where a part must not look
        for (Slot &s : u.slot) { s.x = mk(0, q.data(), N * 4); s.y = mk(1, r.data(), N * 4); }
    }
    std::vector<float> out(N * nF, MARK);
    const auto t0 = clk::now() + std::chrono::milliseconds(50);
    auto now = [&] { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); };
    auto until = [&](double t) { const double l = t - now(); if (l > .2) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(l - .1)); while (now() < t) {} };
    auto load = [&](Unit &u) {
        const int c0 = std::max(u.s - HALO, 0), c1 = std::min(u.e + HALO, NC);
        for (int i = 0; i < nF; i++) {
            u.waitFor(u.ran, i - 1); u.t[i].arrived = fps > 0 ? (i + 1) * 1000 / fps : 0; until(u.t[i].arrived);
            xrt::bo &bo = u.slot[i % 2].x; float *d = bo.map<float *>(); const float *s = &x[N * (i % nD)];
            for (int r = 0; r < H; r++) std::memcpy(d + (size_t)r * W + c0 * M, s + (size_t)r * W + c0 * M, (size_t)(c1 - c0) * M * 4);
            bo.sync(XCL_BO_SYNC_BO_TO_DEVICE); u.t[i].loaded = now(); u.done(u.loaded);
        }
    };
    auto compute = [&](Unit &u) {
        for (int i = 0; i < nF; i++) {
            u.waitFor(u.loaded, i + 1); u.waitFor(u.stored, i - 1); u.t[i].start = now();
            Slot &s = u.slot[i % 2]; auto r = u.k(s.x, s.y, u.prm, u.w, u.b, u.ln, u.s, u.e, u.base);
            if (r.wait() != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("the kernel did not complete");
            u.t[i].end = now(); u.done(u.ran);
        }
    };
    auto store = [&](Unit &u) {
        for (int i = 0; i < nF; i++) {
            u.waitFor(u.ran, i + 1); xrt::bo &bo = u.slot[i % 2].y; bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            const float *s = bo.map<const float *>(); float *d = &out[N * i];
            for (int r = 0; r < H; r++) std::memcpy(d + (size_t)r * W + u.s * M, s + (size_t)r * W + u.s * M, (size_t)(u.e - u.s) * M * 4);
            u.t[i].stored = now(); u.done(u.stored);
        }
    };
    auto guard = [](auto f, Unit &u) { try { f(u); } catch (const std::exception &e) { std::fprintf(stderr, "error: %s\n", e.what()); std::_Exit(1); } };
    std::vector<std::thread> th;
    for (Unit &u : us) { th.emplace_back([&] { guard(load, u); }); th.emplace_back([&] { guard(compute, u); }); th.emplace_back([&] { guard(store, u); }); }
    for (auto &t : th) t.join();

    double end = 0; std::vector<double> all;
    for (int i = 0; i < nF; i++) { double e = 0; for (Unit &u : us) e = std::max(e, u.t[i].stored); end = std::max(end, e); all.push_back(e - us[0].t[i].arrived); }
    std::printf("%d units, %g fps, %d frames: %.3f ms per frame, %.2f frames/s\n", nU, fps, nF, end / nF, 1000 * nF / end);
    for (int j = 0; j < nU; j++) {
        std::vector<double> l, k, s; for (const Times &t : us[j].t) { l.push_back(t.loaded - t.arrived); k.push_back(t.end - t.start); s.push_back(t.stored - t.end); }
        std::printf("  %s %d-%d from %d: kernel median %.3f min %.3f max %.3f ms, store %.3f", cus[first + j].c_str(), us[j].s, us[j].e, us[j].base, med(k), *std::min_element(k.begin(), k.end()), *std::max_element(k.begin(), k.end()), med(s));
        if (fps > 0) std::printf(", load %.3f", med(l)); std::printf(" ms\n");
    }
    if (fps > 0) std::printf("  frame arrived to stored: median %.3f max %.3f ms\n", med(all), *std::max_element(all.begin(), all.end()));
    size_t bad = 0, stray = 0, n = 0; int badF = 0;
    for (int i = 0; i < nF; i++) {
        size_t b = 0; const float *o = &out[N * i], *r = &ref[N * (i % nD)];
        for (const Unit &u : us) for (int y = 0; y < H; y++) for (int c = u.s * M; c < u.e * M; c++) { n++; b += std::memcmp(o + (size_t)y * W + c, r + (size_t)y * W + c, 4) != 0; }
        bad += b; badF += b != 0;
    }
    for (Unit &u : us) for (int q = 0; q < std::min(nF, 2); q++) {
        const float *y = u.slot[q].y.map<const float *>(); for (size_t i = 0; i < N; i++) { const int c = (int)(i % W) / M; if (c < u.s || c >= u.e) stray += y[i] != MARK; }
    }
    std::printf("  %zu pixels compared, %zu differ (%d frames), %zu written outside: %s\n", n, bad, badF, stray, bad + stray ? "FAIL" : "ALL EQUAL");
    return bad + stray ? 2 : 0;
}
} // namespace
int main(int c, char **v) { try { return run(c, v); } catch (const std::exception &e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; } }
