// host_stream.cpp: runs salsun2d_band_df on frames whose lines arrive one
// after another, as from a camera, and measures the delay of the output
// (XRT, no MATLAB). With boundary termination the output of a band does
// not depend on the opposite edge of the frame, so that a band can start
// as soon as its rows and the HALO rows below have arrived.
//
//   host_stream <xclbin> <dir> <mode> <fps> <frames> [bandRows=41] [halo=7]
//
//   mode : band   each band starts when its rows have arrived, on the
//                 compute units in turn
//          split  as band, but only after the whole frame has arrived
//          whole  each frame after it has arrived, all bands on one
//                 unit, the frames on the units in turn (as
//                 salsun2d_band_df_mex runs a sequence)
//   fps  : frames per second of the arrival, the lines evenly spaced
//          without blanking; 0: all lines are there at the start (the
//          throughput)
//   dir  : frames.bin (single, line by line, the n frames of size.txt,
//          repeated), prm.bin, wmem.bin, bmem.bin, ln.bin and, optionally,
//          yref.bin (single, line by line), written by export_band_stream.m
//
// The arrival is simulated: line i of a frame may be read from its time on.
// A unit has two sets of frame buffers and three threads (load, run,
// store), so that the next job is loaded and the previous output stored
// while the kernel runs. The buffers start filled with noise. In the modes
// band and split only the rows of the band with halo inside the frame are
// written, and zeros to the rows of the opposite edge that the kernel also
// reads (its atom extension is circular). Those rows change the output only
// through the rounding of (a + b) / 2 in the atom extension, in the first
// and last rows of the frame; with zeros the output of a frame is always
// the same.
//
// After the run every output frame is compared with yref.bin, and with the
// first output of the same input (exit code 2 if they differ), and the MSE
// to the input is printed.
//
// Build: g++ -O3 -march=native -std=c++17 -I/opt/xilinx/xrt/include
//        host_stream.cpp -o host_stream -L/opt/xilinx/xrt/lib
//        -lxrt_coreutil -luuid -pthread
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
constexpr int MY = 4, P = 24;             // lines of a block row, weights of a word

template <class T> std::vector<T> readBin(const std::string &file, bool optional = false)
{
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    if (!f) {
        if (optional) return {};
        throw std::runtime_error("cannot read " + file);
    }
    std::vector<T> v(static_cast<size_t>(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(T));
    return v;
}

// Bands first .. first + count - 1 of a frame; block rows in0 .. in1 - 1
// are read, those before ready must have arrived, out0 .. out1 - 1 are output
struct Job {
    int frame, first, count, in0, in1, ready, out0, out1;
    double tArrived = 0, tLoaded = 0, tStart = 0, tEnd = 0, tStored = 0;   // ms
};

struct Slot { xrt::bo x, y; };

struct Unit {
    xrt::kernel kernel;
    xrt::bo prm, w, b, ln, sin, sout, q;
    Slot slot[2];
    std::vector<int> jobs;
    int loaded = 0, ran = 0, stored = 0;  // jobs that are through each step
    std::mutex m;
    std::condition_variable cv;

    void done(int &step)
    {
        { std::lock_guard<std::mutex> l(m); step++; }
        cv.notify_all();
    }
    void waitFor(const int &step, int n)
    {
        std::unique_lock<std::mutex> l(m);
        cv.wait(l, [&] { return step >= n; });
    }
};

double median(std::vector<double> v)
{
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

int run(int argc, char **argv)
{
    if (argc < 6) {
        std::printf("usage: host_stream <xclbin> <dir> band|split|whole <fps> <frames> [bandRows] [halo]\n");
        return 1;
    }
    const std::string dir = std::string(argv[2]) + "/", mode = argv[3];
    const double fps = std::atof(argv[4]);
    const int nFrames = std::atoi(argv[5]);
    const int band = argc > 6 ? std::atoi(argv[6]) : 41, halo = argc > 7 ? std::atoi(argv[7]) : 7;
    if (mode != "band" && mode != "split" && mode != "whole") throw std::runtime_error("unknown mode " + mode);
    if (nFrames < 1 || band < 1 || halo < 0 || fps < 0) throw std::runtime_error("invalid argument");

    int szy = 0, szx = 0, nData = 0;
    { std::ifstream f(dir + "size.txt"); if (!(f >> szy >> szx >> nData)) throw std::runtime_error("cannot read size.txt"); }
    const size_t nPix = (size_t)szy * szx;
    const auto frames = readBin<float>(dir + "frames.bin"), yref = readBin<float>(dir + "yref.bin", true);
    if (nData < 1 || frames.size() != nPix * nData || (!yref.empty() && yref.size() != frames.size()))
        throw std::runtime_error("size of frames.bin or yref.bin");
    const auto prm = readBin<float>(dir + "prm.bin"), ln = readBin<float>(dir + "ln.bin");
    const auto wd = readBin<double>(dir + "wmem.bin"), bd = readBin<double>(dir + "bmem.bin");
    const int nRows = szy / MY, nBands = (nRows + band - 1) / band;

    // Weight words: 24 integers of 18 bits (wmem.bin holds the integers)
    const size_t nWords = wd.size() / P;
    std::vector<uint64_t> words(nWords * 8, 0);
    for (size_t i = 0; i < wd.size(); i++) {
        const uint64_t raw = static_cast<uint64_t>(std::llround(wd[i])) & 0x3FFFFu;
        const int bit = 18 * (int)(i % P), off = bit % 64;
        uint64_t *word = &words[i / P * 8 + bit / 64];
        word[0] |= raw << off;
        if (off + 18 > 64) word[1] |= raw >> (64 - off);
    }
    std::vector<int64_t> bias(bd.size());
    for (size_t i = 0; i < bd.size(); i++) bias[i] = std::llround(bd[i] * 134217728.0);   // 2^27

    // The units and their buffers
    xrt::device dev(0);
    xrt::xclbin xb{std::string(argv[1])};
    const auto uuid = dev.load_xclbin(xb);
    std::vector<std::string> cus;
    bool qPort = false;
    for (const auto &k : xb.get_kernels()) {
        if (k.get_name() != "salsun2d_band_df") continue;
        qPort = k.get_num_args() == 11;
        for (const auto &cu : k.get_cus()) { const std::string n = cu.get_name(); cus.push_back(n.substr(n.rfind(':') + 1)); }
    }
    if (cus.empty()) throw std::runtime_error("no unit of salsun2d_band_df in the xclbin");
    const int nUnits = (int)cus.size();
    std::vector<Unit> units(nUnits);
    auto fill = [](xrt::bo &bo, const void *src, size_t bytes) {
        std::memset(bo.map(), 0, bo.size());
        if (src) std::memcpy(bo.map(), src, bytes);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    };
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> noise(-0.5f, 0.5f);
    for (int j = 0; j < nUnits; j++) {
        Unit &u = units[j];
        u.kernel = xrt::kernel(dev, uuid, "salsun2d_band_df:{" + cus[j] + "}");
        u.prm = xrt::bo(dev, 515 * sizeof(float), u.kernel.group_id(1));
        u.w = xrt::bo(dev, words.size() * 8, u.kernel.group_id(2));
        u.b = xrt::bo(dev, bias.size() * 8, u.kernel.group_id(3));
        u.ln = xrt::bo(dev, ln.size() * sizeof(float), u.kernel.group_id(4));
        u.sin = xrt::bo(dev, 160 * sizeof(float), u.kernel.group_id(5));
        u.sout = xrt::bo(dev, 160 * sizeof(float), u.kernel.group_id(7));
        fill(u.prm, prm.data(), std::min<size_t>(prm.size(), 515) * sizeof(float));
        fill(u.w, words.data(), words.size() * 8);
        fill(u.b, bias.data(), bias.size() * 8);
        fill(u.ln, ln.data(), ln.size() * sizeof(float));
        fill(u.sin, nullptr, 0);
        fill(u.sout, nullptr, 0);
        if (qPort) {
            u.q = xrt::bo(dev, (size_t)((band + 2 * halo) / 5) * (szx / 4) * 36 * 64, u.kernel.group_id(8));
            fill(u.q, nullptr, 0);
        }
        for (Slot &s : u.slot) {
            s.x = xrt::bo(dev, nPix * sizeof(float), u.kernel.group_id(0));
            s.y = xrt::bo(dev, nPix * sizeof(float), u.kernel.group_id(6));
            float *x = s.x.map<float *>();
            for (size_t i = 0; i < nPix; i++) x[i] = noise(rng);
            s.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            fill(s.y, nullptr, 0);
        }
    }

    // The jobs, on the units in turn
    auto bandStart = [&](int k) { return std::min(k * band, nRows - band); };
    std::vector<Job> jobs;
    for (int f = 0; f < nFrames; f++) {
        if (mode == "whole") {
            jobs.push_back({f, 0, nBands, 0, nRows, nRows, 0, nRows});
            continue;
        }
        for (int k = 0; k < nBands; k++) {
            const int r0 = bandStart(k), in1 = std::min(r0 + band + halo, nRows);
            // the last band is moved up: the rows it shares with the one before are its own
            jobs.push_back({f, k, 1, std::max(r0 - halo, 0), in1, mode == "split" ? nRows : in1,
                            r0, k + 1 < nBands ? bandStart(k + 1) : nRows});
        }
    }
    for (size_t n = 0; n < jobs.size(); n++) units[n % nUnits].jobs.push_back((int)n);

    std::vector<float> out(nPix * nFrames, 0.0f);          // written here, so that the pages are there

    const auto t0 = clk::now() + std::chrono::milliseconds(50);
    auto now = [&] { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); };
    const double tFrame = fps > 0 ? 1000 / fps : 0;
    // when the block rows before r of frame f have arrived
    auto arrival = [&](int f, int r) { return (f + (double)r / nRows) * tFrame; };
    auto waitUntil = [&](double t) {
        const double left = t - now();
        if (left > 0.2) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(left - 0.1));
        while (now() < t) {}
    };

    // Lines to and from the frame buffers of the kernel (column by column),
    // a few block rows at a time
    constexpr int CHUNK = 2;
    auto load = [&](Unit &u) {
        for (int i = 0; i < (int)u.jobs.size(); i++) {
            Job &j = jobs[u.jobs[i]];
            u.waitFor(u.ran, i - 1);                       // job i - 2 has left the buffer
            xrt::bo &bo = u.slot[i % 2].x;
            float *x = bo.map<float *>();
            const float *src = &frames[nPix * (j.frame % nData)];
            if (mode != "whole") {                         // the rows of the opposite edge
                const int r0 = bandStart(j.first), up = std::max(halo - r0, 0), down = std::max(r0 + band + halo - nRows, 0);
                for (int c = 0; c < szx; c++) {
                    std::fill_n(x + (size_t)c * szy, down * MY, 0.0f);
                    std::fill_n(x + (size_t)(c + 1) * szy - up * MY, up * MY, 0.0f);
                }
            }
            for (int r = j.in0; r < j.in1; r += CHUNK) {
                const int r1 = std::min(r + CHUNK, j.in1);
                waitUntil(arrival(j.frame, r1));
                for (int c = 0; c < szx; c++)
                    for (int l = r * MY; l < r1 * MY; l++) x[(size_t)c * szy + l] = src[(size_t)l * szx + c];
            }
            j.tArrived = arrival(j.frame, j.ready);
            waitUntil(j.tArrived);
            bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            j.tLoaded = now();
            u.done(u.loaded);
        }
    };
    auto compute = [&](Unit &u) {
        for (int i = 0; i < (int)u.jobs.size(); i++) {
            Job &j = jobs[u.jobs[i]];
            Slot &s = u.slot[i % 2];
            u.waitFor(u.loaded, i + 1);
            u.waitFor(u.stored, i - 1);                    // the output of job i - 2 is out
            j.tStart = now();
            xrt::run r = qPort ? u.kernel(s.x, u.prm, u.w, u.b, u.ln, u.sin, s.y, u.sout, u.q, j.first, j.count)
                               : u.kernel(s.x, u.prm, u.w, u.b, u.ln, u.sin, s.y, u.sout, j.first, j.count);
            if (r.wait() != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("the kernel did not complete");
            j.tEnd = now();
            u.done(u.ran);
        }
    };
    auto store = [&](Unit &u) {
        for (int i = 0; i < (int)u.jobs.size(); i++) {
            Job &j = jobs[u.jobs[i]];
            u.waitFor(u.ran, i + 1);
            xrt::bo &bo = u.slot[i % 2].y;
            bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            const float *y = bo.map<const float *>();
            float *dst = &out[nPix * j.frame];
            for (int r = j.out0; r < j.out1; r += CHUNK) {
                const int r1 = std::min(r + CHUNK, j.out1);
                for (int c = 0; c < szx; c++)
                    for (int l = r * MY; l < r1 * MY; l++) dst[(size_t)l * szx + c] = y[(size_t)c * szy + l];
            }
            j.tStored = now();
            u.done(u.stored);
        }
    };
    // an error in a thread ends the program (the others would wait for ever)
    auto guarded = [](auto f, Unit &u) {
        try { f(u); } catch (const std::exception &e) { std::fprintf(stderr, "error: %s\n", e.what()); std::_Exit(1); }
    };
    std::vector<std::thread> threads;
    for (Unit &u : units) {
        threads.emplace_back([&] { guarded(load, u); });
        threads.emplace_back([&] { guarded(compute, u); });
        threads.emplace_back([&] { guarded(store, u); });
    }
    for (auto &t : threads) t.join();

    // The delays, from the start of the arrival of each frame, and that of
    // the lines: the longest time from the arrival of a line to its output,
    // the delay of a display that shows the lines at the same pace
    std::vector<double> firstOut(nFrames, 1e30), lastOut(nFrames, 0), lineDelay(nFrames, 0);
    std::vector<double> tLoad, tWait, tKernel, tStore, tJob;
    double end = 0;
    for (const Job &j : jobs) {
        const double s = j.frame * tFrame;
        firstOut[j.frame] = std::min(firstOut[j.frame], j.tStored - s);
        lastOut[j.frame] = std::max(lastOut[j.frame], j.tStored - s);
        lineDelay[j.frame] = std::max(lineDelay[j.frame], j.tStored - arrival(j.frame, j.out0));
        tLoad.push_back(j.tLoaded - j.tArrived);
        tWait.push_back(j.tStart - j.tLoaded);
        tKernel.push_back(j.tEnd - j.tStart);
        tStore.push_back(j.tStored - j.tEnd);
        tJob.push_back(j.tStored - j.tArrived);
        end = std::max(end, j.tStored);
    }
    std::printf("%s, %d units, %d bands, %g fps, %d frames\n", mode.c_str(), nUnits, nBands, fps, nFrames);
    if (fps > 0) {
        auto line = [&](const char *name, const std::vector<double> &v) {
            std::printf("  %-34s median %7.2f  max %7.2f ms\n", name, median(v), *std::max_element(v.begin(), v.end()));
        };
        line("frame start to first output", firstOut);
        line("frame start to last output", lastOut);
        line("line in to line out, longest", lineDelay);
        line("job: arrival to loaded", tLoad);
        line("job: loaded to start", tWait);
        line("job: kernel", tKernel);
        line("job: kernel end to stored", tStore);
        line("job: arrival to stored", tJob);
        // does the delay grow (the units too slow for the arrival)?
        const int h = std::max(1, nFrames / 10);
        std::printf("  frame start to last output, first and last %d frames: %.2f and %.2f ms\n", h,
                    median({lastOut.begin(), lastOut.begin() + h}), median({lastOut.end() - h, lastOut.end()}));
    } else {
        std::printf("  %.3f ms per frame, %.2f frames/s; kernel %.3f ms per job (median)\n", end / nFrames,
                    1000 * nFrames / end, median(tKernel));
    }
    // the outputs of the same input, and the MSE to it
    int unlike = 0;
    for (int f = nData; f < nFrames; f++)
        unlike += std::memcmp(&out[nPix * f], &out[nPix * (f % nData)], nPix * sizeof(float)) != 0;
    std::printf("  %d of %d repeated frames differ from the first output of the same input\n", unlike, std::max(nFrames - nData, 0));
    auto mse = [&](const float *y, const float *x) {
        double e = 0;
        for (size_t i = 0; i < nPix; i++) e += ((double)y[i] - x[i]) * ((double)y[i] - x[i]);
        return e / nPix;
    };
    for (int f = 0; f < std::min(nFrames, nData); f++) {
        const float *a = &out[nPix * f], *x = &frames[nPix * f];
        std::printf("  frame %d: MSE %.6g", f, mse(a, x));
        if (!yref.empty()) {
            const float *b = &yref[nPix * f];
            double e = 0;
            size_t n = 0, top = 0, bottom = 0;               // block rows from each edge
            for (size_t i = 0; i < nPix; i++) {
                if (std::memcmp(a + i, b + i, sizeof(float)) == 0) continue;
                const double d = std::fabs((double)a[i] - b[i]);
                e = d <= e ? e : d;                        // a NaN stays
                n++;
                const size_t row = i / szx / MY;
                if (row < (size_t)nRows / 2) top = std::max(top, row + 1);
                else bottom = std::max(bottom, nRows - row);
            }
            std::printf(", of yref.bin %.6g", mse(b, x));
            if (n) std::printf("; %zu pixels differ, by up to %.3g, in the first %zu and last %zu block rows", n, e, top, bottom);
            else std::printf("; identical");
        }
        std::printf("\n");
    }
    return unlike ? 2 : 0;
}

} // namespace

int main(int argc, char **argv)
{
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
