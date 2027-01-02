#pragma once

#include "fasta_tensor_loader.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace fasta_detail {

// Every GPU-touching call the loader makes. Internal: lets tests simulate a missing or
// failing GPU on machines without one.
struct DeviceOps {
    std::function<bool()> cuda_available;
    std::function<int()> cuda_device_count;
    std::function<torch::Tensor(int64_t size, torch::ScalarType dtype)> allocate_pinned;
    std::function<torch::Tensor(const torch::Tensor&, torch::Device, bool non_blocking)> to_device;
    std::function<torch::Tensor(const torch::Tensor&)> to_host;
    std::function<void(torch::Device)> synchronize;
};

DeviceOps default_device_ops();

std::vector<GenomicSequence> load_fasta_tensors_with(
    const std::filesystem::path& filepath, const FastaLoadOptions& options, const DeviceOps& ops);

} // namespace fasta_detail
