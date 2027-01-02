// Simulates a missing or failing GPU through DeviceOps, so it runs on any machine.
// "GPU" tensors are CPU clones remembered by FakeGpu, which can tell them apart later.

#include "fasta_device_ops.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using fasta_detail::DeviceOps;
using fasta_detail::load_fasta_tensors_with;

namespace {

#undef CHECK  // torch defines its own, which aborts instead of throwing
#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            throw std::runtime_error(                                                   \
                std::string("CHECK failed at line ") + std::to_string(__LINE__) +       \
                ": " + #cond);                                                          \
        }                                                                               \
    } while (0)

constexpr int kNever = std::numeric_limits<int>::max();

struct FakeGpu {
    bool available = true;
    int good_copies = kNever;  // copies to the GPU that succeed before it fails
    int good_pinned = kNever;  // pinned allocations that succeed before they fail
    bool copy_back_works = true;
    bool sync_works = true;

    int copies = 0;
    int pinned = 0;
    int copies_back = 0;
    std::vector<torch::Tensor> on_gpu;  // kept alive so addresses stay unique

    bool holds(const torch::Tensor& t) const {
        for (const auto& g : on_gpu) {
            if (g.data_ptr() == t.data_ptr()) {
                return true;
            }
        }
        return false;
    }

    DeviceOps ops() {
        DeviceOps o;
        o.cuda_available = [this] { return available; };
        o.cuda_device_count = [this] { return available ? 1 : 0; };
        o.allocate_pinned = [this](int64_t size, torch::ScalarType dtype) {
            TORCH_CHECK(pinned < good_pinned, "simulated pinned allocation failure");
            ++pinned;
            return torch::empty({size}, torch::TensorOptions().dtype(dtype));
        };
        o.to_device = [this](const torch::Tensor& t, torch::Device, bool) {
            TORCH_CHECK(copies < good_copies, "simulated CUDA out of memory");
            ++copies;
            on_gpu.push_back(t.clone());
            return on_gpu.back();
        };
        o.to_host = [this](const torch::Tensor& t) {
            TORCH_CHECK(copy_back_works, "simulated lost GPU");
            ++copies_back;
            return t.clone();
        };
        o.synchronize = [this](torch::Device) {
            TORCH_CHECK(sync_works, "simulated asynchronous copy failure");
        };
        return o;
    }
};

FastaLoadOptions gpu_options() {
    FastaLoadOptions o;
    o.to_cuda = true;
    o.track_soft_mask = true;
    return o;
}

void check_same(const std::vector<GenomicSequence>& got, const std::vector<GenomicSequence>& want) {
    CHECK(got.size() == want.size());
    for (size_t i = 0; i < got.size(); ++i) {
        CHECK(got[i].id == want[i].id);
        CHECK(got[i].comment == want[i].comment);
        CHECK(got[i].length == want[i].length);
        CHECK(got[i].is_fastq == want[i].is_fastq);
        CHECK(got[i].ambiguous_count == want[i].ambiguous_count);
        CHECK(torch::equal(got[i].sequence, want[i].sequence));
        CHECK(torch::equal(got[i].quality, want[i].quality));
        CHECK(torch::equal(got[i].soft_mask, want[i].soft_mask));
    }
}

// True when every tensor is on the (fake) GPU, false when none is. A mix is an error.
bool all_on_gpu(const FakeGpu& gpu, const std::vector<GenomicSequence>& records) {
    size_t held = 0;
    for (const auto& r : records) {
        held += gpu.holds(r.sequence) + gpu.holds(r.quality) + gpu.holds(r.soft_mask);
    }
    CHECK(held == 0 || held == records.size() * 3);
    return held != 0;
}

template <typename Fn>
std::string error_of(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

struct Fixture {
    std::string path;
    std::vector<GenomicSequence> expected;  // plain CPU load
};

void test_healthy_gpu_keeps_everything_on_gpu(const Fixture& f) {
    FakeGpu gpu;
    const auto got = load_fasta_tensors_with(f.path, gpu_options(), gpu.ops());
    check_same(got, f.expected);
    CHECK(all_on_gpu(gpu, got));
    CHECK(gpu.copies_back == 0);
}

void test_missing_gpu(const Fixture& f) {
    FakeGpu gpu;
    gpu.available = false;
    const auto got = load_fasta_tensors_with(f.path, gpu_options(), gpu.ops());
    check_same(got, f.expected);
    CHECK(gpu.copies == 0);

    auto opts = gpu_options();
    opts.on_cuda_error = CudaErrorPolicy::Raise;
    const auto err = error_of([&] { load_fasta_tensors_with(f.path, opts, gpu.ops()); });
    CHECK(err.find("CUDA") != std::string::npos);
}

// Three tensors per record, so this fails on every tensor of every record in turn.
void test_gpu_failure_at_every_copy(const Fixture& f) {
    const int total = static_cast<int>(f.expected.size()) * 3;
    for (int n = 0; n < total; ++n) {
        FakeGpu gpu;
        gpu.good_copies = n;
        const auto got = load_fasta_tensors_with(f.path, gpu_options(), gpu.ops());
        check_same(got, f.expected);
        CHECK(!all_on_gpu(gpu, got));
        CHECK(gpu.copies_back == (n / 3) * 3);  // only finished records are copied back
    }
}

void test_lost_gpu_reparses_on_cpu(const Fixture& f) {
    FakeGpu gpu;
    gpu.good_copies = 4;
    gpu.copy_back_works = false;
    const auto got = load_fasta_tensors_with(f.path, gpu_options(), gpu.ops());
    check_same(got, f.expected);
    CHECK(!all_on_gpu(gpu, got));
}

void test_asynchronous_copy_failure_reparses_on_cpu(const Fixture& f) {
    FakeGpu gpu;
    gpu.sync_works = false;
    gpu.copy_back_works = false;
    const auto got = load_fasta_tensors_with(f.path, gpu_options(), gpu.ops());
    check_same(got, f.expected);
    CHECK(!all_on_gpu(gpu, got));
}

void test_pinned_failure_uses_normal_memory_and_keeps_gpu(const Fixture& f) {
    for (int n = 0; n < 4; ++n) {
        FakeGpu gpu;
        gpu.good_pinned = n;
        auto opts = gpu_options();
        opts.pinned_memory = true;
        const auto got = load_fasta_tensors_with(f.path, opts, gpu.ops());
        check_same(got, f.expected);
        CHECK(all_on_gpu(gpu, got));
    }
}

void test_raise_policy_propagates(const Fixture& f) {
    auto opts = gpu_options();
    opts.on_cuda_error = CudaErrorPolicy::Raise;

    FakeGpu copy_fails;
    copy_fails.good_copies = 4;
    auto err = error_of([&] { load_fasta_tensors_with(f.path, opts, copy_fails.ops()); });
    CHECK(err.find("simulated CUDA out of memory") != std::string::npos);
    CHECK(copy_fails.copies_back == 0);

    FakeGpu pinned_fails;
    pinned_fails.good_pinned = 0;
    opts.pinned_memory = true;
    err = error_of([&] { load_fasta_tensors_with(f.path, opts, pinned_fails.ops()); });
    CHECK(err.find("simulated pinned allocation failure") != std::string::npos);
}

// The fallback must never hide a broken input file.
void test_bad_file_still_throws_after_fallback(const fs::path& dir) {
    const auto path = (dir / "bad.fq").string();
    std::ofstream(path) << "@ok\nACGT\n+\nIIII\n@bad\nACGT\n+\nII\n";
    FakeGpu gpu;
    gpu.good_copies = 0;
    const auto want = error_of([&] { load_fasta_tensors(path); });
    const auto got = error_of([&] { load_fasta_tensors_with(path, gpu_options(), gpu.ops()); });
    CHECK(!want.empty());
    CHECK(got == want);
}

#if defined(__unix__) || defined(__APPLE__)
// A pipe can only be read once: report the GPU error instead of blocking on a second read.
void test_lost_gpu_on_a_pipe_reports_gpu_error(const fs::path& dir) {
    const auto path = (dir / "pipe.fq").string();
    CHECK(::mkfifo(path.c_str(), 0600) == 0);
    std::thread writer([&] { std::ofstream(path) << "@a\nAC\n+\nII\n@b\nGT\n+\nII\n"; });
    FakeGpu gpu;
    gpu.good_copies = 4;
    gpu.copy_back_works = false;
    const auto err = error_of([&] { load_fasta_tensors_with(path, gpu_options(), gpu.ops()); });
    writer.join();
    CHECK(err.find("simulated") != std::string::npos);
}
#endif

} // namespace

int main() {
    const fs::path dir =
        fs::temp_directory_path() / ("ftl_fallback_test_" + std::to_string(::getpid()));
    fs::create_directories(dir);

    Fixture f;
    f.path = (dir / "reads.fq").string();
    std::ofstream(f.path) << "@r1 lane=1\nACGTN\n+\nIIIII\n@r2\ntgca\n+\n!!II\n@r3\nGG\n+\nI!\n";
    FastaLoadOptions cpu;
    cpu.track_soft_mask = true;
    f.expected = load_fasta_tensors(f.path, cpu);

    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"healthy GPU", [&] { test_healthy_gpu_keeps_everything_on_gpu(f); }},
        {"missing GPU", [&] { test_missing_gpu(f); }},
        {"GPU failure at every copy", [&] { test_gpu_failure_at_every_copy(f); }},
        {"lost GPU reparses", [&] { test_lost_gpu_reparses_on_cpu(f); }},
        {"asynchronous failure reparses", [&] { test_asynchronous_copy_failure_reparses_on_cpu(f); }},
        {"pinned failure keeps GPU", [&] { test_pinned_failure_uses_normal_memory_and_keeps_gpu(f); }},
        {"raise policy", [&] { test_raise_policy_propagates(f); }},
        {"bad file after fallback", [&] { test_bad_file_still_throws_after_fallback(dir); }},
#if defined(__unix__) || defined(__APPLE__)
        {"lost GPU on a pipe", [&] { test_lost_gpu_on_a_pipe_reports_gpu_error(dir); }},
#endif
    };

    int failed = 0;
    for (const auto& [name, run] : tests) {
        try {
            run();
            std::cout << "[PASS] " << name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << name << ": " << std::string(e.what()).substr(0, 160) << "\n";
        }
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    return failed == 0 ? 0 : 1;
}
