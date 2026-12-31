#include "fasta_tensor_loader.hpp"
#include "fasta_parser_core.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

std::vector<GenomicSequence> load_fasta_tensors(
    const std::string& filepath, const FastaLoadOptions& options) {
    fasta_detail::ParserConfig parser_cfg;
    parser_cfg.max_invalid_fraction = options.max_invalid_fraction;
    parser_cfg.track_soft_mask = options.track_soft_mask;
    parser_cfg.rna_mode = options.rna_mode;
    parser_cfg.parse_quality = options.parse_quality;
    parser_cfg.phred_offset = options.phred_offset;
    parser_cfg.skip_invalid_records = options.skip_invalid_records;

    fasta_detail::validate_parser_config(parser_cfg);
    if (options.device_index < 0) {
        throw std::out_of_range(
            "Invalid CUDA device_index=" + std::to_string(options.device_index) +
            " (must be >= 0).");
    }

    // Avoid initializing CUDA driver state on pure-CPU loads (safe in forked DataLoader workers).
    const bool cuda_available =
        (options.to_cuda || options.pinned_memory) ? torch::cuda::is_available() : false;

    torch::Device target_device(torch::kCPU);
    if (options.to_cuda) {
        if (cuda_available) {
            const int device_count = static_cast<int>(torch::cuda::device_count());
            if (options.device_index >= device_count) {
                throw std::out_of_range(
                    "Invalid CUDA device_index=" + std::to_string(options.device_index) +
                    " (available CUDA devices: " + std::to_string(device_count) + ").");
            }
            target_device = torch::Device(torch::kCUDA, options.device_index);
        } else {
            const std::string warning =
                "[Warning] Requesting CUDA (device: " + std::to_string(options.device_index) +
                "), runtime/driver not available. Falling back to CPU.\n";
            std::cerr << warning;
        }
    }
    const bool use_cuda = options.to_cuda && cuda_available;
    const bool use_pinned = options.pinned_memory && cuda_available;

    std::vector<GenomicSequence> contigs;

    torch::Tensor staged_seq;
    torch::Tensor staged_qual;
    torch::Tensor staged_mask;

    auto allocate_record = [&](int64_t seq_len, bool has_quality, bool has_soft_mask) {
        fasta_detail::RecordBuffers bufs;

        auto seq_opts = torch::TensorOptions()
                            .dtype(torch::kInt8)
                            .device(torch::kCPU)
                            .pinned_memory(use_pinned);
        staged_seq = torch::empty({seq_len}, seq_opts);
        bufs.sequence = staged_seq.data_ptr<int8_t>();

        if (has_quality) {
            auto qual_opts = torch::TensorOptions()
                                 .dtype(torch::kUInt8)
                                 .device(torch::kCPU)
                                 .pinned_memory(use_pinned);
            staged_qual = torch::empty({seq_len}, qual_opts);
            bufs.quality = staged_qual.data_ptr<uint8_t>();
        } else {
            staged_qual = torch::Tensor();
        }

        if (has_soft_mask) {
            auto mask_opts = torch::TensorOptions()
                                 .dtype(torch::kBool)
                                 .device(torch::kCPU)
                                 .pinned_memory(use_pinned);
            staged_mask = torch::empty({seq_len}, mask_opts);
            bufs.soft_mask = staged_mask.data_ptr<bool>();
        } else {
            staged_mask = torch::Tensor();
        }

        return bufs;
    };

    auto commit_record = [&](fasta_detail::ParsedRecordMeta&& meta, bool keep) {
        if (!keep) {
            staged_seq = torch::Tensor();
            staged_qual = torch::Tensor();
            staged_mask = torch::Tensor();
            return;
        }

        torch::Tensor final_seq;
        torch::Tensor final_qual;
        torch::Tensor final_mask;

        if (use_cuda) {
            final_seq = staged_seq.to(target_device, options.non_blocking_dma);
            if (staged_qual.defined()) {
                final_qual = staged_qual.to(target_device, options.non_blocking_dma);
            }
            if (staged_mask.defined()) {
                final_mask = staged_mask.to(target_device, options.non_blocking_dma);
            }
        } else {
            final_seq = std::move(staged_seq);
            if (staged_qual.defined()) {
                final_qual = std::move(staged_qual);
            }
            if (staged_mask.defined()) {
                final_mask = std::move(staged_mask);
            }
        }

        staged_seq = torch::Tensor();
        staged_qual = torch::Tensor();
        staged_mask = torch::Tensor();

        GenomicSequence record;
        record.id = std::move(meta.id);
        record.comment = std::move(meta.comment);
        record.length = meta.length;
        record.is_fastq = meta.is_fastq;
        record.sequence = std::move(final_seq);
        record.quality = std::move(final_qual);
        record.ambiguous_count = meta.ambiguous_count;
        record.invalid_count = meta.invalid_count;
        record.soft_mask = std::move(final_mask);

        contigs.push_back(std::move(record));
    };

    fasta_detail::parse_fasta_fastq_stream(
        filepath, parser_cfg, allocate_record, commit_record);

    return contigs;
}
