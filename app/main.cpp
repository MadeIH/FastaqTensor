#include "fasta_tensor_loader.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " <filepath> [options]\n"
              << "Options:\n"
              << "  --cuda                Transfer loaded tensors to CUDA GPU\n"
              << "  --device <int>        CUDA device index (default: 0)\n"
              << "  --on-cuda-error <fallback|raise>\n"
              << "                        If the GPU is missing or fails: load on CPU, or stop (default: fallback)\n"
              << "  --pinned              Use CUDA pinned host memory\n"
              << "  --sync-dma            Disable non-blocking H2D DMA\n"
              << "  --soft-mask           Emit boolean soft-mask tensor for lowercase bases\n"
              << "  --dna-strict          Treat RNA 'U'/'u' as ambiguous (4) instead of 'T' (3)\n"
              << "  --no-quality          Skip FASTQ quality tensor (~17% faster, 50% less RAM/VRAM)\n"
              << "  --phred64             Decode FASTQ qualities as Phred+64 (default: Phred+33)\n"
              << "  --max-invalid <float> Maximum fraction of invalid bytes allowed [0.0, 1.0]\n"
              << "  --skip-invalid        Skip records exceeding --max-invalid instead of failing\n"
              << "  -h, --help            Show this help message\n";
}

int parse_int_arg(const char* flag, const std::string& raw) {
    if (raw.empty()) {
        throw std::invalid_argument(std::string("Empty integer value for ") + flag);
    }
    std::size_t pos = 0;
    int value = 0;
    try {
        value = std::stoi(raw, &pos);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument(
            std::string("Invalid integer value '") + raw + "' for " + flag);
    } catch (const std::out_of_range&) {
        throw std::invalid_argument(
            std::string("Out-of-range integer value '") + raw + "' for " + flag);
    }
    if (pos != raw.size()) {
        throw std::invalid_argument(
            std::string("Invalid integer value '") + raw + "' for " + flag);
    }
    return value;
}

double parse_double_arg(const char* flag, const std::string& raw) {
    if (raw.empty()) {
        throw std::invalid_argument(std::string("Empty numeric value for ") + flag);
    }
    std::size_t pos = 0;
    double value = 0.0;
    try {
        value = std::stod(raw, &pos);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument(
            std::string("Invalid numeric value '") + raw + "' for " + flag);
    } catch (const std::out_of_range&) {
        throw std::invalid_argument(
            std::string("Out-of-range numeric value '") + raw + "' for " + flag);
    }
    if (pos != raw.size() || !std::isfinite(value)) {
        throw std::invalid_argument(
            std::string("Invalid numeric value '") + raw + "' for " + flag);
    }
    return value;
}

const char* format_dtype(const torch::Tensor& t) {
    const auto st = t.scalar_type();
    if (st == torch::kInt8) {
        return "int8";
    }
    if (st == torch::kUInt8) {
        return "uint8";
    }
    if (st == torch::kBool) {
        return "bool";
    }
    return torch::toString(st);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }

    std::string filepath;
    FastaLoadOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--cuda") {
                options.to_cuda = true;
            } else if (arg == "--device") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("--device requires an integer argument");
                }
                options.device_index = parse_int_arg("--device", argv[++i]);
            } else if (arg == "--on-cuda-error") {
                const std::string value = (i + 1 < argc) ? argv[++i] : "";
                if (value == "fallback") {
                    options.on_cuda_error = CudaErrorPolicy::Fallback;
                } else if (value == "raise") {
                    options.on_cuda_error = CudaErrorPolicy::Raise;
                } else {
                    throw std::invalid_argument("--on-cuda-error requires 'fallback' or 'raise'");
                }
            } else if (arg == "--pinned") {
                options.pinned_memory = true;
            } else if (arg == "--sync-dma") {
                options.non_blocking_dma = false;
            } else if (arg == "--soft-mask") {
                options.track_soft_mask = true;
            } else if (arg == "--dna-strict") {
                options.rna_mode = false;
            } else if (arg == "--no-quality") {
                options.parse_quality = false;
            } else if (arg == "--phred64") {
                options.phred_offset = 64;
            } else if (arg == "--max-invalid") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("--max-invalid requires a floating-point argument");
                }
                options.max_invalid_fraction = parse_double_arg("--max-invalid", argv[++i]);
            } else if (arg == "--skip-invalid") {
                options.skip_invalid_records = true;
            } else if (!arg.empty() && arg[0] == '-') {
                throw std::invalid_argument("Unknown option: " + arg);
            } else if (filepath.empty()) {
                filepath = arg;
            } else {
                throw std::invalid_argument("Unexpected positional argument: " + arg);
            }
        }

        if (filepath.empty()) {
            print_usage(argv[0]);
            return 2;
        }

        std::cout << "[+] Processing FASTA/FASTQ file: " << filepath << "\n";
        const auto start_time = std::chrono::steady_clock::now();

        std::vector<GenomicSequence> contigs = load_fasta_tensors(filepath, options);

        if (options.to_cuda && torch::cuda::is_available()) {
            try {
                torch::cuda::synchronize(options.device_index);
            } catch (const c10::Error& e) {
                const std::string reason = e.what_without_backtrace();
                if (!contigs.empty() && contigs[0].sequence.is_cuda()) {
                    throw std::runtime_error("CUDA failed while finishing GPU copies: " + reason);
                }
                // The loader already fell back to CPU, so the records are intact.
                std::cerr << "[Warning] CUDA synchronize failed (" << reason
                          << "). Records are on the CPU.\n";
            }
        }

        const auto end_time = std::chrono::steady_clock::now();
        const std::chrono::duration<double, std::milli> elapsed_ms = end_time - start_time;

        if (contigs.empty()) {
            throw std::runtime_error("No valid sequences found in file: " + filepath);
        }

        int64_t total_bases = 0;
        int64_t total_ambiguous = 0;
        int64_t total_invalid = 0;
        for (const auto& c : contigs) {
            total_bases += c.length;
            total_ambiguous += c.ambiguous_count;
            total_invalid += c.invalid_count;
        }

        const double seconds = elapsed_ms.count() / 1000.0;
        const double mbp_per_sec =
            (seconds > 0.0) ? (static_cast<double>(total_bases) / 1e6) / seconds : 0.0;

        std::cout << "Successfully mapped " << (contigs[0].is_fastq ? "FASTQ" : "FASTA")
                  << " to tensors.\n";
        std::cout << " -> Records loaded: " << contigs.size() << "\n";
        std::cout << " -> Total bases:    " << total_bases
                  << " (ambiguous: " << total_ambiguous
                  << ", invalid: " << total_invalid << ")\n";
        std::cout << " -> First tensor:   shape=" << contigs[0].sequence.sizes()
                  << ", dtype=" << format_dtype(contigs[0].sequence)
                  << ", device=" << contigs[0].sequence.device() << "\n";
        if (contigs[0].quality.defined()) {
            std::cout << " -> Quality tensor: shape=" << contigs[0].quality.sizes()
                      << ", dtype=" << format_dtype(contigs[0].quality) << "\n";
        }
        std::cout << " -> Execution time: " << elapsed_ms.count() << " ms ("
                  << mbp_per_sec << " Mbp/s)\n";
    } catch (const std::exception& e) {
        std::cerr << "Fatal Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
