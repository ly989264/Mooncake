#pragma once

// Batch-write timing of Client::BatchPut and Client::BatchUpsert (P/D diagnostics).
//
// Included by client_service.cpp only, after its own includes. The measured functions hold one line per phase
// boundary, each the declaration of an object of this file:
//
//   BatchWrite            just before StartBatchPut / StartBatchUpsert: phase 1 starts. Its path argument says
//                         whether the call asks for allocation in the same node. It owns the record of the call
//                         and writes it when it goes out of scope, after the call's results are collected.
//   Mark(kAfterStart)     after StageWriteBuffersForRemoteReplicas: phase 1 ends and phase 2 starts, on both
//                         write paths.
//   PreferSameNodeSubmit  not used on Mooncake 0.3.14: both write paths submit at the same place, so phase 2
//                         starts after StageWriteBuffersForRemoteReplicas on the prefer-same-node path as
//                         well, and the record keeps the same phases on both. Kept for a version that
//                         submits the prefer-same-node path in a function of its own (0.3.13 did): there it
//                         stands at that function's entry and, without an enclosing BatchWrite, owns a
//                         record of its own whose start is not known (no phase 1, no total, complete=false).
//   Mark(kAfterSubmit)    after the transfers are submitted: phase 2 ends.
//   Mark(kAfterWait)      after the transfers are waited for: phase 3 ends.
//   Mark(kEnd)            after FinalizeBatchPut / FinalizeBatchUpsert: phase 4 and the total end.
//
// RecordNotStarted writes the record of a write that the configuration check rejected before phase 1.
//
// The open record is found through a thread-local pointer, so that the measured functions keep their signatures.
// A Mark with no open record does nothing. A call that ends by an exception writes no record. Everything here has
// internal linkage except pd_timing_drain, the one name the library exports in addition.

#include <pthread.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <optional>

#include "pd_timing_level.h"
#include "types.h"

namespace mooncake {
namespace pd_timing {
namespace {

using Clock = std::chrono::steady_clock;

// Unscoped, so that the declarations in the measured functions stay short (pd_timing::kAfterStart).
enum Path { kNormal, kPreferSameNode };
enum Point { kAfterStart, kSubmitBegin, kAfterSubmit, kAfterWait, kEnd };

// The time points of one call.
struct Record {
    bool is_upsert = false;
    bool prefer_same_node = false;
    bool start_known = false;
    bool ended = false;
    uint64_t bytes = 0;
    Clock::time_point begin{};
    Clock::time_point after_start{};
    Clock::time_point submit_begin{};
    Clock::time_point after_submit{};
    Clock::time_point after_wait{};
    Clock::time_point end{};
};

thread_local Record* g_open_record = nullptr;

[[nodiscard]] uint64_t DurationUsBetween(Clock::time_point start, Clock::time_point end) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
}

// Sum of the slice lengths of the operations.
template <class Ops>
uint64_t SubmittedBytes(const Ops& ops) {
    uint64_t total = 0;
    for (const auto& op : ops) {
        for (const auto& slice : op.slices) {
            total += slice.size;
        }
    }
    return total;
}

// Keys whose final result is an error, counted as CollectResults reports them: an already-existing object is a
// success (Put semantics).
template <class Ops>
size_t FailedKeys(const Ops& ops) {
    size_t failed = 0;
    for (const auto& op : ops) {
        if (!op.result.has_value() && op.result.error() != ErrorCode::OBJECT_ALREADY_EXISTS) {
            ++failed;
        }
    }
    return failed;
}

// Batch-write timing records, kept in the process and handed out by pd_timing_drain() (not glog, not stderr, no files).
//
// Kept only when MC_PD_TIMING is not "0" and PD_DIAG_LEVEL is level 3 (pd_timing_level.h).
// The calling thread formats the record (one JSON object and a newline) and puts it into a bounded ring (16384 slots);
// a full ring drops the record and counts it. There is no thread of its own: whoever loaded the library calls
// pd_timing_drain() (the P/D diagnostics' node filter does so once a second from its timer thread), which copies the
// oldest whole records into the caller's buffer and frees their slots. Every minute, at the end of a drain call, an
// mc_timing_stats record carries written (records handed out so far), dropped and queue_max. All state is plain data with
// static initialisers: there is no static object with a destructor, and the records still in the ring are lost at exit.
// pthread_atfork: prepare locks the ring, the parent unlocks it, the child re-initialises the lock and empties the ring.

// Compile-time overrides for tests only (a smaller ring, a shorter stats interval); the values below are the defaults.
#ifndef MC_PD_TIMING_STATS_SECONDS
#define MC_PD_TIMING_STATS_SECONDS 60
#endif
#ifndef MC_PD_TIMING_SLOTS
#define MC_PD_TIMING_SLOTS 16384
#endif

constexpr size_t kPdSlots = MC_PD_TIMING_SLOTS;
constexpr size_t kPdSlotBytes = 640;

struct PdSlot {
    uint32_t len;
    char data[kPdSlotBytes];
};

struct PdState {
    pthread_mutex_t mu;
    PdSlot* ring;        // calloc'ed on first use, never freed
    size_t head;         // oldest slot
    size_t count;
    uint64_t written;    // records handed out by pd_timing_drain
    uint64_t dropped;
    uint64_t queue_max;
    int64_t last_stats;  // monotonic ns of the last mc_timing_stats record (0: the first drain call sets it)
    int enabled;         // -1 not decided, 0 off, 1 on
};

PdState g_pd = {PTHREAD_MUTEX_INITIALIZER, nullptr, 0, 0, 0, 0, 0, 0, -1};
pthread_once_t g_pd_once = PTHREAD_ONCE_INIT;

void PdAtforkPrepare() { pthread_mutex_lock(&g_pd.mu); }
void PdAtforkParent() { pthread_mutex_unlock(&g_pd.mu); }
void PdAtforkChild() {
    pthread_mutex_init(&g_pd.mu, nullptr);
    g_pd.head = 0;
    g_pd.count = 0;
    g_pd.written = 0;
    g_pd.dropped = 0;
    g_pd.queue_max = 0;
    g_pd.last_stats = 0;
}

void PdInitOnce() {
    const auto level = ParseDiagLevel(std::getenv("PD_DIAG_LEVEL"));
    const bool on = ParseTimingSwitch(std::getenv("MC_PD_TIMING"));
    g_pd.enabled = (on && level.level == 3) ? 1 : 0;
    if (g_pd.enabled) {
        g_pd.ring = static_cast<PdSlot*>(std::calloc(kPdSlots, sizeof(PdSlot)));
        if (g_pd.ring == nullptr) g_pd.enabled = 0;
    }
    if (g_pd.enabled) pthread_atfork(PdAtforkPrepare, PdAtforkParent, PdAtforkChild);
}

int64_t PdWallNs() {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

int64_t PdMonoNs() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

// Put one record (the JSON object, no newline) into the ring.
void PdEnqueue(const char* json, int json_len) {
    const bool fits = json_len > 0 && static_cast<size_t>(json_len) + 1 <= kPdSlotBytes;
    pthread_mutex_lock(&g_pd.mu);
    if (!fits || g_pd.count >= kPdSlots) {
        ++g_pd.dropped;
    } else {
        PdSlot& s = g_pd.ring[(g_pd.head + g_pd.count) % kPdSlots];
        std::memcpy(s.data, json, json_len);
        s.data[json_len] = '\n';
        s.len = static_cast<uint32_t>(json_len + 1);
        ++g_pd.count;
        if (g_pd.count > g_pd.queue_max) g_pd.queue_max = g_pd.count;
    }
    pthread_mutex_unlock(&g_pd.mu);
}

bool PdTimingOn() {
    pthread_once(&g_pd_once, PdInitOnce);
    return g_pd.enabled == 1;
}

void WriteRecord(const Record& r, size_t keys, size_t failed_keys) {
    if (!PdTimingOn()) return;
    // Unknown start (BatchWriteWhenPreferSameNode called without an enclosing BatchWrite): no phase1 and no total,
    // complete=false. The fields are left out rather than written as 0, so that a reader finds them missing.
    const int64_t wall = PdWallNs();  // inside the call, after the results are collected: within the caller's [start, end]
    char phase1[64] = "", total[48] = "";
    if (r.start_known) {
        std::snprintf(phase1, sizeof(phase1), ",\"phase1_start_batch_put_us\":%llu",
                      static_cast<unsigned long long>(DurationUsBetween(r.begin, r.after_start)));
        std::snprintf(total, sizeof(total), ",\"total_us\":%llu",
                      static_cast<unsigned long long>(DurationUsBetween(r.begin, r.end)));
    }
    char json[kPdSlotBytes];
    const int n = std::snprintf(
        json, sizeof(json),
        "{\"event\":\"%s\",\"version\":1,\"wall_ns\":%lld,\"pid\":%d,\"native_tid\":%ld,\"submitted_keys\":%zu,"
        "\"submitted_bytes\":%llu%s,\"phase2_submit_transfers_us\":%llu,\"phase3_wait_transfers_us\":%llu,"
        "\"phase4_finalize_batch_put_us\":%llu%s,\"timing_scope\":\"%s\",\"status\":\"%s\",\"complete\":%s,"
        "\"failed_keys\":%zu}",
        r.is_upsert ? "mc_batch_upsert" : "mc_batch_put", static_cast<long long>(wall), static_cast<int>(getpid()),
        static_cast<long>(syscall(SYS_gettid)), keys, static_cast<unsigned long long>(r.bytes), phase1,
        static_cast<unsigned long long>(DurationUsBetween(r.submit_begin, r.after_submit)),
        static_cast<unsigned long long>(DurationUsBetween(r.after_submit, r.after_wait)),
        static_cast<unsigned long long>(DurationUsBetween(r.after_wait, r.end)), total,
        r.prefer_same_node ? "prefer_same_node_full" : "normal_full", failed_keys == 0 ? "ok" : "error",
        r.start_known ? "true" : "false", failed_keys);
    if (n > 0 && static_cast<size_t>(n) < sizeof(json)) PdEnqueue(json, n);
}

void WriteNotStarted(bool is_upsert, size_t keys, uint64_t bytes) {
    if (!PdTimingOn()) return;
    const int64_t wall = PdWallNs();
    char json[kPdSlotBytes];
    const int n = std::snprintf(
        json, sizeof(json),
        "{\"event\":\"%s\",\"version\":1,\"wall_ns\":%lld,\"pid\":%d,\"native_tid\":%ld,\"submitted_keys\":%zu,"
        "\"submitted_bytes\":%llu,\"timing_scope\":\"prefer_same_node_not_started\",\"phase_status\":\"not_started\","
        "\"status\":\"error\",\"complete\":false}",
        is_upsert ? "mc_batch_upsert" : "mc_batch_put", static_cast<long long>(wall), static_cast<int>(getpid()),
        static_cast<long>(syscall(SYS_gettid)), keys, static_cast<unsigned long long>(bytes));
    if (n > 0 && static_cast<size_t>(n) < sizeof(json)) PdEnqueue(json, n);
}

// The record of one BatchPut or BatchUpsert call (see the top of this file).
template <class Ops>
class BatchWrite {
   public:
    BatchWrite(const Ops& ops, bool is_upsert, Path path, bool start_known = true)
        : ops_(ops), outer_(g_open_record), exceptions_(std::uncaught_exceptions()) {
        // Timing off: no record is opened, so the Marks and the destructor do nothing either.
        if (PdTimingOn()) Open(is_upsert, path, start_known);
    }

    ~BatchWrite() {
        g_open_record = outer_;
        if (!record_.ended || std::uncaught_exceptions() > exceptions_) return;
        if (record_.prefer_same_node) record_.bytes = SubmittedBytes(ops_);
        WriteRecord(record_, ops_.size(), FailedKeys(ops_));
    }

    BatchWrite(const BatchWrite&) = delete;
    BatchWrite& operator=(const BatchWrite&) = delete;

   private:
    // Out of line: written inline here, it made the library export two more template instances.
    __attribute__((noinline)) void Open(bool is_upsert, Path path, bool start_known) {
        record_.is_upsert = is_upsert;
        record_.prefer_same_node = path == kPreferSameNode;
        record_.start_known = start_known;
        // The normal path counts the bytes before phase 1; the prefer-same-node path after finalization.
        if (!record_.prefer_same_node) record_.bytes = SubmittedBytes(ops_);
        if (start_known) record_.begin = Clock::now();
        g_open_record = &record_;
    }

    const Ops& ops_;
    Record record_;
    Record* outer_;
    int exceptions_;
};

class Mark {
   public:
    explicit Mark(Point point) {
        Record* r = g_open_record;
        if (r == nullptr) return;
        const auto now = Clock::now();
        switch (point) {
            case kAfterStart:
                r->after_start = now;
                r->submit_begin = now;
                break;
            case kSubmitBegin:
                r->submit_begin = now;
                break;
            case kAfterSubmit:
                r->after_submit = now;
                break;
            case kAfterWait:
                r->after_wait = now;
                break;
            case kEnd:
                r->end = now;
                r->ended = true;
                break;
        }
    }
};

template <class Ops>
class PreferSameNodeSubmit {
   public:
    PreferSameNodeSubmit(const Ops& ops, bool is_upsert) {
        if (g_open_record == nullptr) own_.emplace(ops, is_upsert, kPreferSameNode, false);
        Mark mark(kSubmitBegin);
    }

   private:
    std::optional<BatchWrite<Ops>> own_;
};

template <class Ops>
void RecordNotStarted(const Ops& ops, bool is_upsert) {
    WriteNotStarted(is_upsert, ops.size(), SubmittedBytes(ops));
}

}  // namespace
}  // namespace pd_timing

// Copies the oldest whole records in the ring (each one JSON object and a newline) into buf, at most cap bytes, and
// frees their slots; every MC_PD_TIMING_STATS_SECONDS an mc_timing_stats record follows them. Returns the number of
// bytes written: 0 when there is nothing (or the records are off), -1 when buf is null. A record is never split, so a
// cap of 640 bytes or more always makes progress. Holds the ring's lock only for the copy; never blocks otherwise.
extern "C" __attribute__((visibility("default"))) ssize_t pd_timing_drain(char* buf, size_t cap) {
    using namespace pd_timing;
    if (buf == nullptr) return -1;
    if (!PdTimingOn()) return 0;
    const int64_t mono = PdMonoNs();
    size_t used = 0;
    pthread_mutex_lock(&g_pd.mu);
    while (g_pd.count > 0) {
        const PdSlot& s = g_pd.ring[g_pd.head];
        if (used + s.len > cap) break;
        std::memcpy(buf + used, s.data, s.len);
        used += s.len;
        g_pd.head = (g_pd.head + 1) % kPdSlots;
        --g_pd.count;
        ++g_pd.written;
    }
    if (g_pd.last_stats == 0) {
        g_pd.last_stats = mono;
    } else if (mono - g_pd.last_stats >= static_cast<int64_t>(MC_PD_TIMING_STATS_SECONDS) * 1000000000) {
        char line[192];
        const int n = std::snprintf(line, sizeof(line),
                                    "{\"event\":\"mc_timing_stats\",\"version\":1,\"wall_ns\":%lld,\"pid\":%d,"
                                    "\"written\":%llu,\"dropped\":%llu,\"queue_max\":%llu}\n",
                                    static_cast<long long>(PdWallNs()), static_cast<int>(getpid()),
                                    static_cast<unsigned long long>(g_pd.written),
                                    static_cast<unsigned long long>(g_pd.dropped),
                                    static_cast<unsigned long long>(g_pd.queue_max));
        if (n > 0 && static_cast<size_t>(n) < sizeof(line) && used + n <= cap) {
            std::memcpy(buf + used, line, n);
            used += n;
            g_pd.last_stats = mono;
        }
    }
    pthread_mutex_unlock(&g_pd.mu);
    return static_cast<ssize_t>(used);
}

}  // namespace mooncake
