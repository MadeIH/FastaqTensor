//
// Created by made on 8/13/26.
//

#include "fasta_tensor_loader.hpp"
#include <iostream>
#include <stdexcept>
#include <array>
#include <cstdint>
#include <zlib.h>
#include "third-party/kseq.h"

// Initialize the kseq parser macro with zlib's gzread
KSEQ_INIT(gzFile, gzread);
/**
 * @brief Generates an immutable, 64-byte-aligned ASCII-to-ordinal lookup table.
 * Encoding: A/a -> 0, C/c -> 1, G/g -> 2, T/t -> 3, Ambiguous/N -> 4.
 */
namespace {
    constexpr auto create_ascii_lut() {
        alignas(64) std::array<int8_t, 256> lut{};
        for (size_t i = 0; i < 256; ++i) {
            lut[i] = 4; // Default fallback for ambiguous or unknown characters
        }
        lut['A'] = lut['a'] = 0;
        lut['C'] = lut['c'] = 1;
        lut['G'] = lut['g'] = 2;
        lut['T'] = lut['t'] = 3;
        return lut;
    }
    static constexpr auto ASCII_TO_ORDINAL = create_ascii_lut();

    struct GzFileDeleter {
        void operator()(gzFile fp) const noexcept {
            if (fp) gzclose(fp);
        }
    };

    using UniqueGzFile = std::unique_ptr<gzFile, GzFileDeleter>;

    struct KseqDeleter {
         void operator()(kseq_t *seq) const noexcept {
            if (seq) kseq_destroy(seq);
        }
    };
    using UniqueKseq = std::unique_ptr<kseq_t, KseqDeleter>;
}
// Compile-time initialized LUT resident in rodata segment

std::vector<GenomicSequence> load_fasta_tensors(const std::string& filepath, const FastaLoadOptions& options) {

    gzFile fp = gzopen(filepath.c_str(), "r");
    if (!fp) {
        throw std::runtime_error("I/O Trap: Unable to open file stream at: " + filepath);
    }

    kseq_t* seq = kseq_init(fp);
    if (!seq) {
        gzclose(fp);
        throw std::runtime_error("Resource Allocation Failure: Failed to initialize kseq_t state.");
    }

    std::vector<GenomicSequence> contigs;
        const bool cuda_available = torch::cuda::is_available();
        torch::Device target_device(torch::kCPU);
        torch::Device cuda_device(torch::kCUDA, options.device_index);

        if (options.to_cuda) {
             if (cuda_available) {
                 target_device = torch::Device(torch::kCUDA, options.device_index);
             } else {
                 std::cerr << "[Warning] Requesting CUDA (device: " << options.device_index
                           << "),runtime/driver not avaiable. "
                           << "fallback to CPU.\n";
             }
         }

    const bool pinned_memory = options.pinned_memory && cuda_available;

    while (kseq_read(seq) >= 0) {
        const int64_t seq_len = static_cast<int64_t>(seq->seq.l);
        if (seq_len == 0) {
            continue;
        }
        auto tensor_options = torch::TensorOptions()
             .dtype(torch::kInt8)
             .device(torch::kCPU)
             .pinned_memory(options.pinned_memory && cuda_available);

        torch::Tensor host_tensor = torch::empty({seq_len}, tensor_options);

        int8_t* raw_tensor_ptr = host_tensor.data_ptr<int8_t>();
        const char* raw_seq_ptr = seq->seq.s;

        #pragma GCC ivdep
        for (int64_t i = 0; i < seq_len; ++i) {
            raw_tensor_ptr[i] = ASCII_TO_ORDINAL[static_cast<uint8_t>(raw_seq_ptr[i])];
        }

        torch::Tensor final_tensor;
        if (options.to_cuda && cuda_available) {
            torch::Device target_device(torch::kCUDA, options.device_index);
            final_tensor = host_tensor.to(target_device, options.non_blocking_dma);
        } else {
            final_tensor = host_tensor;
        }

        contigs.push_back(GenomicSequence{
            .id = std::string(seq->name.s, seq->name.l),
            .comment = (seq->comment.l > 0) ? std::string(seq->comment.s, seq->comment.l) : "",
            .length = seq_len,
            .sequence = std::move(final_tensor)
        });
    }

    if (contigs.empty()) {
        throw std::runtime_error("No valid or empty file.");
    }

    return contigs;
}

