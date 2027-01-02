#include "fasta_tensor_loader.hpp"
#include "fasta_device_ops.hpp"
#include "fasta_parser_core.hpp"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

// Records already on the GPU cannot be recovered, so the file has to be parsed again.
struct GpuRecordsLost : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void warn(const std::string& message) {
    std::cerr << "[Warning] " + message + "\n";
}

} // namespace

namespace fasta_detail {

DeviceOps default_device_ops() {
    DeviceOps ops;
    ops.cuda_available = [] { return torch::cuda::is_available(); };
    ops.cuda_device_count = [] { return static_cast<int>(torch::cuda::device_count()); };
    ops.allocate_pinned = [](int64_t size, torch::ScalarType dtype) {
        return torch::empty(
            {size},
            torch::TensorOptions().dtype(dtype).device(torch::kCPU).pinned_memory(true));
    };
    ops.to_device = [](const torch::Tensor& t, torch::Device device, bool non_blocking) {
        return t.to(device, non_blocking);
    };
    ops.to_host = [](const torch::Tensor& t) { return t.to(torch::kCPU); };
    ops.synchronize = [](torch::Device device) { torch::cuda::synchronize(device.index()); };
    return ops;
}

std::vector<GenomicSequence> load_fasta_tensors_with(
    const std::filesystem::path& filepath, const FastaLoadOptions& options, const DeviceOps& ops) {
    validate_fasta_load_options(options);

    fasta_detail::ParserConfig parser_cfg;
    parser_cfg.max_invalid_fraction = options.max_invalid_fraction;
    parser_cfg.track_soft_mask = options.track_soft_mask;
    parser_cfg.rna_mode = options.rna_mode;
    parser_cfg.parse_quality = options.parse_quality;
    parser_cfg.phred_offset = options.phred_offset;
    parser_cfg.skip_invalid_records = options.skip_invalid_records;

    // Avoid initializing CUDA driver state on pure-CPU loads (safe in forked DataLoader workers).
    const bool cuda_available =
        (options.to_cuda || options.pinned_memory) ? ops.cuda_available() : false;

    const bool can_fall_back = options.on_cuda_error == CudaErrorPolicy::Fallback;

    torch::Device target_device(torch::kCPU);
    if (options.to_cuda) {
        if (cuda_available) {
            const int device_count = ops.cuda_device_count();
            if (options.device_index >= device_count) {
                throw std::out_of_range(
                    "Invalid CUDA device_index=" + std::to_string(options.device_index) +
                    " (available CUDA devices: " + std::to_string(device_count) + ").");
            }
            target_device = torch::Device(torch::kCUDA, options.device_index);
        } else {
            const std::string problem =
                "Requesting CUDA (device: " + std::to_string(options.device_index) +
                "), runtime/driver not available.";
            if (!can_fall_back) {
                throw std::runtime_error(problem);
            }
            warn(problem + " Falling back to CPU.");
        }
    }
    bool use_cuda = options.to_cuda && cuda_available;
    bool use_pinned = options.pinned_memory && cuda_available;

    std::vector<GenomicSequence> contigs;

    torch::Tensor staged_seq;
    torch::Tensor staged_qual;
    torch::Tensor staged_mask;

    auto allocate_host = [&](int64_t size, torch::ScalarType dtype) {
        if (use_pinned) {
            try {
                return ops.allocate_pinned(size, dtype);
            } catch (const c10::Error& e) {
                if (!can_fall_back) {
                    throw;
                }
                use_pinned = false;
                warn(std::string("Pinned memory allocation failed (") +
                     e.what_without_backtrace() + "). Using regular memory.");
            }
        }
        return torch::empty({size}, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
    };

    // Keeps all records on one device: brings the finished ones back before continuing on CPU.
    auto continue_on_cpu = [&](const std::string& reason) {
        use_cuda = false;
        use_pinned = false;
        try {
            for (auto& record : contigs) {
                for (auto* tensor : {&record.sequence, &record.quality, &record.soft_mask}) {
                    if (tensor->defined()) {
                        *tensor = ops.to_host(*tensor);
                    }
                }
            }
        } catch (const c10::Error&) {
            throw GpuRecordsLost(reason);
        }
        warn("CUDA copy failed (" + reason + "). Falling back to CPU for the whole file.");
    };

    auto allocate_record = [&](int64_t seq_len, bool has_quality, bool has_soft_mask) {
        fasta_detail::RecordBuffers bufs;

        staged_seq = allocate_host(seq_len, torch::kInt8);
        bufs.sequence = staged_seq.data_ptr<int8_t>();

        if (has_quality) {
            staged_qual = allocate_host(seq_len, torch::kUInt8);
            bufs.quality = staged_qual.data_ptr<uint8_t>();
        } else {
            staged_qual = torch::Tensor();
        }

        if (has_soft_mask) {
            staged_mask = allocate_host(seq_len, torch::kBool);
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
            try {
                final_seq = ops.to_device(staged_seq, target_device, options.non_blocking_dma);
                if (staged_qual.defined()) {
                    final_qual =
                        ops.to_device(staged_qual, target_device, options.non_blocking_dma);
                }
                if (staged_mask.defined()) {
                    final_mask =
                        ops.to_device(staged_mask, target_device, options.non_blocking_dma);
                }
            } catch (const c10::Error& e) {
                if (!can_fall_back) {
                    throw;
                }
                continue_on_cpu(e.what_without_backtrace());
            }
        }
        if (!use_cuda) {
            final_seq = std::move(staged_seq);
            final_qual = std::move(staged_qual);
            final_mask = std::move(staged_mask);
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

    try {
        fasta_detail::parse_fasta_fastq_stream(
            filepath, parser_cfg, allocate_record, commit_record);

        // Non-blocking copies can fail after they return; find out while we can still recover.
        if (use_cuda && can_fall_back && options.non_blocking_dma) {
            try {
                ops.synchronize(target_device);
            } catch (const c10::Error& e) {
                throw GpuRecordsLost(e.what_without_backtrace());
            }
        }
        return contigs;
    } catch (const GpuRecordsLost& e) {
        // Pipes and other streams cannot be read twice.
        std::error_code ec;
        if (!std::filesystem::is_regular_file(filepath, ec)) {
            throw std::runtime_error(
                std::string("CUDA failed and '") + fasta_detail::path_to_utf8_display(filepath) +
                "' cannot be read again on the CPU: " + e.what());
        }
        warn(std::string("CUDA failed (") + e.what() + "). Loading the file again on the CPU.");
    }

    contigs.clear();
    FastaLoadOptions cpu_options = options;
    cpu_options.to_cuda = false;
    cpu_options.pinned_memory = false;
    return load_fasta_tensors_with(filepath, cpu_options, ops);
}

} // namespace fasta_detail

void validate_fasta_load_options(const FastaLoadOptions& options) {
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
    if (options.on_cuda_error != CudaErrorPolicy::Fallback &&
        options.on_cuda_error != CudaErrorPolicy::Raise) {
        throw std::invalid_argument(
            "FastaLoadOptions.on_cuda_error must be Fallback or Raise.");
    }
}

std::vector<GenomicSequence> load_fasta_tensors(
    const std::filesystem::path& filepath, const FastaLoadOptions& options) {
    return fasta_detail::load_fasta_tensors_with(
        filepath, options, fasta_detail::default_device_ops());
}
