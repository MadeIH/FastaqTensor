#include "fasta_tensor_loader.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " <filepath> [options]\n"
              << "Options (value options accept both --flag <value> and --flag=<value>):\n"
              << "  --cuda                Transfer loaded tensors to CUDA GPU\n"
              << "  --device <int>        CUDA device index (default: 0)\n"
              << "  --on-cuda-error <fallback|raise>\n"
              << "                        If the GPU is missing or fails: load on CPU, or stop (default: fallback)\n"
              << "  --pinned              Use CUDA pinned host memory\n"
              << "  --sync-dma            Disable non-blocking H2D DMA\n"
              << "  --soft-mask           Emit boolean soft-mask tensor for lowercase bases\n"
              << "  --dna-strict          Treat RNA 'U'/'u' as ambiguous (4) instead of 'T' (3)\n"
              << "  --no-quality          Skip FASTQ quality tensor (~17% faster, 50% less RAM/VRAM)\n"
              << "  --phred-offset <int>  Decode FASTQ qualities using ASCII offset [0, 126] (default: 33)\n"
              << "  --phred64             Shorthand for --phred-offset 64\n"
              << "  --max-invalid <float> Maximum fraction of invalid bytes allowed [0.0, 1.0]\n"
              << "  --skip-invalid        Skip records exceeding --max-invalid instead of failing\n"
              << "  -h, --help            Show this help message\n";
}

// Converts all of `raw` with std::stoi / std::stod, or throws naming the flag.
template <typename Convert>
auto parse_number(const char* kind, const std::string& flag, const std::string& raw,
                  Convert convert) {
    if (raw.empty()) {
        throw std::invalid_argument(std::string("Empty ") + kind + " value for " + flag);
    }
    const std::string shown = std::string(kind) + " value '" + raw + "' for " + flag;
    try {
        std::size_t used = 0;
        const auto value = convert(raw, &used);
        if (used == raw.size()) {
            return value;
        }
    } catch (const std::invalid_argument&) {
        // Reported below, together with trailing characters.
    } catch (const std::out_of_range&) {
        throw std::invalid_argument("Out-of-range " + shown);
    }
    throw std::invalid_argument("Invalid " + shown);
}

int parse_int_arg(const std::string& flag, const std::string& raw) {
    return parse_number("integer", flag, raw,
                        [](const std::string& s, std::size_t* used) { return std::stoi(s, used); });
}

double parse_double_arg(const std::string& flag, const std::string& raw) {
    const double value =
        parse_number("numeric", flag, raw,
                     [](const std::string& s, std::size_t* used) { return std::stod(s, used); });
    if (!std::isfinite(value)) {
        throw std::invalid_argument("Invalid numeric value '" + raw + "' for " + flag);
    }
    return value;
}

CudaErrorPolicy parse_cuda_error_policy(const std::string& flag, const std::string& raw) {
    if (raw == "fallback") {
        return CudaErrorPolicy::Fallback;
    }
    if (raw == "raise") {
        return CudaErrorPolicy::Raise;
    }
    throw std::invalid_argument(flag + " requires 'fallback' or 'raise'");
}

struct OptionSpec {
    const char* name;
    const char* value_description;  // nullptr when the option takes no value
    void (*apply)(FastaLoadOptions& options, const std::string& flag, const std::string& value);
};

using Opts = FastaLoadOptions;
using Str = const std::string;

const OptionSpec kOptions[] = {
    {"--cuda", nullptr, [](Opts& o, Str&, Str&) { o.to_cuda = true; }},
    {"--pinned", nullptr, [](Opts& o, Str&, Str&) { o.pinned_memory = true; }},
    {"--sync-dma", nullptr, [](Opts& o, Str&, Str&) { o.non_blocking_dma = false; }},
    {"--soft-mask", nullptr, [](Opts& o, Str&, Str&) { o.track_soft_mask = true; }},
    {"--dna-strict", nullptr, [](Opts& o, Str&, Str&) { o.rna_mode = false; }},
    {"--no-quality", nullptr, [](Opts& o, Str&, Str&) { o.parse_quality = false; }},
    {"--phred64", nullptr, [](Opts& o, Str&, Str&) { o.phred_offset = 64; }},
    {"--skip-invalid", nullptr, [](Opts& o, Str&, Str&) { o.skip_invalid_records = true; }},
    {"--device", "an integer argument",
     [](Opts& o, Str& flag, Str& value) { o.device_index = parse_int_arg(flag, value); }},
    {"--phred-offset", "an integer argument",
     [](Opts& o, Str& flag, Str& value) { o.phred_offset = parse_int_arg(flag, value); }},
    {"--max-invalid", "a floating-point argument",
     [](Opts& o, Str& flag, Str& value) { o.max_invalid_fraction = parse_double_arg(flag, value); }},
    {"--on-cuda-error", "'fallback' or 'raise'",
     [](Opts& o, Str& flag, Str& value) { o.on_cuda_error = parse_cuda_error_policy(flag, value); }},
};

const OptionSpec& find_option(const std::string& flag, const std::string& arg) {
    for (const OptionSpec& spec : kOptions) {
        if (flag == spec.name) {
            return spec;
        }
    }
    throw std::invalid_argument("Unknown option: " + arg);
}

// A command-line option, split into its name and the value of `--flag=value`, if any.
struct OptionArg {
    std::string flag;
    std::optional<std::string> inline_value;
};

OptionArg split_option(const std::string& arg) {
    if (arg == "-") {
        throw std::invalid_argument(
            "'-' is not supported; use /dev/stdin to read standard input "
            "(or ./- for a file named '-')");
    }
    const std::size_t eq = arg.rfind("--", 0) == 0 ? arg.find('=') : std::string::npos;
    if (eq == std::string::npos) {
        return {arg, std::nullopt};
    }
    return {arg.substr(0, eq), arg.substr(eq + 1)};
}

void reject_inline_value(const OptionArg& option) {
    if (option.inline_value) {
        throw std::invalid_argument("Option " + option.flag + " does not accept a value");
    }
}

// Returns the option's value (empty if it takes none), advancing `i` when it is the next argument.
std::string take_value(const OptionSpec& spec, const OptionArg& option,
                       const std::vector<std::string>& args, std::size_t& i) {
    if (spec.value_description == nullptr) {
        reject_inline_value(option);
        return {};
    }
    if (option.inline_value) {
        return *option.inline_value;
    }
    if (i + 1 >= args.size()) {
        throw std::invalid_argument(option.flag + " requires " + spec.value_description);
    }
    return args[++i];
}

struct CliRequest {
    std::string filepath;
    FastaLoadOptions options;
    bool show_help = false;
};

void set_filepath(CliRequest& request, const std::string& arg) {
    if (!request.filepath.empty()) {
        throw std::invalid_argument("Unexpected positional argument: " + arg);
    }
    request.filepath = arg;
}

CliRequest parse_cli(const std::vector<std::string>& args) {
    CliRequest request;
    bool positional_only = false;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (positional_only || arg.empty() || arg[0] != '-') {
            set_filepath(request, arg);
            continue;
        }
        if (arg == "--") {
            positional_only = true;
            continue;
        }

        const OptionArg option = split_option(arg);
        if (option.flag == "-h" || option.flag == "--help") {
            reject_inline_value(option);
            request.show_help = true;
            return request;
        }

        const OptionSpec& spec = find_option(option.flag, arg);
        spec.apply(request.options, option.flag, take_value(spec, option, args, i));
    }
    return request;
}

// Waits for pending GPU copies, so the timing covers them.
void finish_gpu_copies(const FastaLoadOptions& options,
                       const std::vector<GenomicSequence>& contigs) {
    if (!options.to_cuda || !torch::cuda::is_available()) {
        return;
    }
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

void print_summary(const std::vector<GenomicSequence>& contigs,
                   std::chrono::duration<double, std::milli> elapsed_ms) {
    const GenomicSequence& first = contigs.front();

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

    std::cout << "Successfully mapped " << (first.is_fastq ? "FASTQ" : "FASTA")
              << " to tensors.\n";
    std::cout << " -> Records loaded:   " << contigs.size() << "\n";
    std::cout << " -> Total bases:      " << total_bases
              << " (ambiguous: " << total_ambiguous
              << ", invalid: " << total_invalid << ")\n";
    std::cout << " -> First tensor:     shape=" << first.sequence.sizes()
              << ", dtype=" << format_dtype(first.sequence)
              << ", device=" << first.sequence.device() << "\n";
    if (first.quality.defined()) {
        std::cout << " -> Quality tensor:   shape=" << first.quality.sizes()
                  << ", dtype=" << format_dtype(first.quality) << "\n";
    }
    if (first.soft_mask.defined()) {
        std::cout << " -> Soft-mask tensor: shape=" << first.soft_mask.sizes()
                  << ", dtype=" << format_dtype(first.soft_mask) << "\n";
    }
    std::cout << " -> Execution time:   " << elapsed_ms.count() << " ms ("
              << mbp_per_sec << " Mbp/s)\n";
}

void load_and_report(const CliRequest& request) {
    std::cout << "[+] Processing FASTA/FASTQ file: " << request.filepath << "\n";

    const auto start_time = std::chrono::steady_clock::now();
    const std::vector<GenomicSequence> contigs =
        load_fasta_tensors(request.filepath, request.options);
    finish_gpu_copies(request.options, contigs);
    const auto end_time = std::chrono::steady_clock::now();

    if (contigs.empty()) {
        throw std::runtime_error("No valid sequences found in file: " + request.filepath);
    }
    print_summary(contigs, end_time - start_time);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const CliRequest request = parse_cli({argv + 1, argv + argc});
        if (request.show_help || request.filepath.empty()) {
            print_usage(argv[0]);
            return request.show_help ? 0 : 2;
        }
        load_and_report(request);
    } catch (const std::exception& e) {
        std::cerr << "Fatal Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
