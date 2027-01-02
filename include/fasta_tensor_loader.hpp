#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>
#include <torch/torch.h>

struct GenomicSequence {
    std::string id;
    std::string comment;
    int64_t length = 0;
    bool is_fastq = false;
    torch::Tensor sequence;      // int8: A=0, C=1, G=2, T/U=3, IUPAC-ambiguous=4, invalid=5
    torch::Tensor quality;       // uint8: ASCII - phred_offset (defined iff is_fastq && parse_quality)
    int64_t ambiguous_count = 0;
    int64_t invalid_count = 0;
    torch::Tensor soft_mask;     // bool: true for lowercase input bases (defined iff track_soft_mask)
};

// What to do when `to_cuda` is requested but the GPU is missing or fails while loading.
enum class CudaErrorPolicy {
    Fallback,  // warn and return every record on the CPU
    Raise,     // throw
};

struct FastaLoadOptions {
    bool to_cuda = false;
    int device_index = 0;
    bool pinned_memory = false;
    bool non_blocking_dma = true;
    double max_invalid_fraction = 0.0;
    bool track_soft_mask = false;
    bool rna_mode = true;        // true: 'U'/'u' -> 3; false: 'U'/'u' -> 4 (ambiguous)
    bool parse_quality = true;   // false skips FASTQ quality validation/allocation (~17% faster, 50% less tensor RAM)
    int phred_offset = 33;
    bool skip_invalid_records = false;
    CudaErrorPolicy on_cuda_error = CudaErrorPolicy::Fallback;
};

void validate_fasta_load_options(const FastaLoadOptions& options);

// Load plain or gzip-compressed FASTA/FASTQ records into contiguous PyTorch tensors.
// Note: Plain FASTA truncated mid-sequence, multi-member .gz cut cleanly between members,
// and trailing non-gzip bytes after a complete gzip trailer require external checksums to detect.
std::vector<GenomicSequence> load_fasta_tensors(
    const std::filesystem::path& filepath, const FastaLoadOptions& options = FastaLoadOptions{});
