#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <torch/torch.h>

struct GenomicSequence {
    std::string id;
    std::string comment;
    int64_t length = 0;
    bool is_fastq = false;
    torch::Tensor sequence;      // int8 ordinal codes: A=0, C=1, G=2, T(/U)=3, IUPAC-ambiguous=4, invalid=5
    torch::Tensor quality;       // uint8 Phred scores (ASCII - phred_offset) when is_fastq && parse_quality
    int64_t ambiguous_count = 0; // bytes that are legitimate IUPAC ambiguity codes (N, R, Y, ...)
    int64_t invalid_count = 0;
    torch::Tensor soft_mask;     // bool mask (true where input character was lowercase) when track_soft_mask
};

struct FastaLoadOptions {
    bool to_cuda = false;            // Safe default: keep datasets on CPU unless explicitly moved to GPU
    int device_index = 0;
    bool pinned_memory = false;      // Safe default: opt-in CUDA page-locked host memory
    bool non_blocking_dma = true;
    double max_invalid_fraction = 0.0;
    bool track_soft_mask = false;
    bool rna_mode = true;            // Map RNA Uracil 'U'/'u' -> 3 (same slot as 'T'/'t'); false -> ambiguous (4)

    // Decode FASTQ Phred qualities into a parallel uint8 tensor (enabled by default).
    // Performance & memory note: on FASTQ inputs, quality validation + decoding adds ~17%
    // parse time on short reads and doubles per-record tensor memory (1 byte/base sequence +
    // 1 byte/base quality on host/GPU). Set `parse_quality = false` when Phred scores are not needed.
    bool parse_quality = true;
    int phred_offset = 33;           // Phred+33 (Sanger / Illumina 1.8+) or Phred+64
    bool skip_invalid_records = false;
};

// Parse a plain or gzip-compressed FASTA/FASTQ file into PyTorch tensors.
//
// Detected corruption & format errors (throws std::runtime_error):
//   - Gzip stream truncated mid-member (Z_BUF_ERROR) or with corrupt deflate/CRC data.
//   - FASTQ records missing '+' separator/quality lines, quality length != sequence length,
//     or out-of-range Phred bytes for `phred_offset`.
//   - FASTA ('>') records containing unexpected '+' lines, dangling '>'/'@' at EOF, or
//     mixed FASTA and FASTQ records within the same file.
//   - Sequence records exceeding `max_invalid_fraction` (unless `skip_invalid_records = true`).
//
// Format-inherent undetectable truncation boundaries:
//   - Plain (uncompressed) FASTA has no end-of-record length header or checksum; a file cut
//     cleanly mid-sequence after valid IUPAC bases is indistinguishable from a shorter contig.
//   - Concatenated multi-member / BGZF `.gz` files truncated at an exact gzip member boundary
//     end with a valid member trailer and cannot be flagged as truncated by gzip framing alone.
//   - Trailing non-gzip bytes after a complete gzip trailer are ignored by zlib per RFC 1952.
std::vector<GenomicSequence> load_fasta_tensors(
    const std::string& filepath, const FastaLoadOptions& options = FastaLoadOptions{});
