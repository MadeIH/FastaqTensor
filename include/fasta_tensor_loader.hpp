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
    int64_t ambiguous_count = 0; // bytes that are legitimate IUPAC ambiguity codes (N, R, Y, ...)
    int64_t invalid_count = 0;
    torch::Tensor soft_mask;
};

struct FastaLoadOptions {
    bool to_cuda = true;
    int device_index = 0;
    bool pinned_memory = true;
    bool non_blocking_dma = true;
    double max_invalid_fraction = 0.0;
    bool track_soft_mask = false;
};

std::vector<GenomicSequence> load_fasta_tensors(
    const std::string& filepath, const FastaLoadOptions& options = FastaLoadOptions{});