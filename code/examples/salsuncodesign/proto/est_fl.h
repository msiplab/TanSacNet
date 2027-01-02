// est_fl.h: the estimator of est_df.h for flow_top.cpp. The end of the groups comes with the tags instead of their
// number, and results come out also when no next group follows.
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
#pragma once
#include "est_df.h"
#ifdef __SYNTHESIS__
#define TASKS_BEGIN
#define TASK(...) __VA_ARGS__;
#define TASKS_END
#else                            // in C the tasks of a dataflow are threads: results return to earlier tasks
#include <thread>
#include <vector>
#define TASKS_BEGIN std::vector<std::thread> th_;
// (counted as tasks: else the check of the RTL simulation for empty reads takes every wait for a deadlock)
#define TASK(...) hls::stream_globals<false>::incr_task_counter(); th_.emplace_back([&] { __VA_ARGS__; });
#define TASKS_END for (auto &t_ : th_) { t_.join(); hls::stream_globals<false>::decr_task_counter(); }
#endif
namespace estdf_fl {
typedef ap_uint<3> tag_t;       // number of an estimator, 0 to 4
typedef ap_uint<4> ctag_t;      // the same with bit 3: the last group
void est_engine(hls::stream<estdf::row_t> &features, hls::stream<estdf::arow_t> &angles, const estdf::wraw_t *wmem,
                const estdf::braw_t *bmem, const float *lnmem, hls::stream<ctag_t> &tags, bool load);
}
