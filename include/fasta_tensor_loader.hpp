#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <torch/torch.h>

struct GenomicSequence {
    std::string id;
    std::string comment;
    int64_t length;
    torch::Tensor sequence;
};

struct FastaLoadOptions {
    bool to_cuda = true;
    int device_index = 0;
    bool pinned_memory = true;
    bool non_blocking_dma = true;
};

std::vector<GenomicSequence> load_fasta_tensors(
    const std::string& filepath, const FastaLoadOptions& options = FastaLoadOptions{});