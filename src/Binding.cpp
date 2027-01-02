#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
#include "fasta_tensor_loader.hpp"

namespace py = pybind11;

namespace {

CudaErrorPolicy parse_cuda_error_policy(const std::string& value) {
    if (value == "fallback") {
        return CudaErrorPolicy::Fallback;
    }
    if (value == "raise") {
        return CudaErrorPolicy::Raise;
    }
    throw std::invalid_argument(
        "on_cuda_error must be 'fallback' or 'raise', got '" + value + "'");
}

const char* cuda_error_policy_name(CudaErrorPolicy policy) {
    return policy == CudaErrorPolicy::Raise ? "raise" : "fallback";
}

} // namespace

PYBIND11_MODULE(fasta_tensor_loader, m) {
    // Converting a torch::Tensor to Python dereferences type objects that only `import torch`
    // initializes; without this, reading `rec.sequence` before importing torch segfaults.
    py::module_::import("torch");

    m.doc() =
        "FASTA/FASTQ to PyTorch Tensor loader (plain and .gz, GIL-released).\n\n"
        "Set `parse_quality=False` when FASTQ Phred scores are not needed. Plain FASTA cut\n"
        "mid-sequence, multi-member .gz cut between members, and trailing bytes after a\n"
        "complete gzip trailer cannot be detected from file framing alone.";

    py::class_<FastaLoadOptions>(
        m,
        "FastaLoadOptions",
        "Options for `load_fasta_tensors` (`parse_quality=True` adds ~17% short-read parse "
        "time and 2x tensor memory on FASTQ)."
    )
        .def(
            py::init([](bool to_cuda,
                        int device_index,
                        bool pinned_memory,
                        bool non_blocking_dma,
                        double max_invalid_fraction,
                        bool track_soft_mask,
                        bool rna_mode,
                        bool parse_quality,
                        int phred_offset,
                        bool skip_invalid_records,
                        const std::string& on_cuda_error) {
                FastaLoadOptions opts;
                opts.to_cuda = to_cuda;
                opts.device_index = device_index;
                opts.pinned_memory = pinned_memory;
                opts.non_blocking_dma = non_blocking_dma;
                opts.max_invalid_fraction = max_invalid_fraction;
                opts.track_soft_mask = track_soft_mask;
                opts.rna_mode = rna_mode;
                opts.parse_quality = parse_quality;
                opts.phred_offset = phred_offset;
                opts.skip_invalid_records = skip_invalid_records;
                opts.on_cuda_error = parse_cuda_error_policy(on_cuda_error);
                validate_fasta_load_options(opts);
                return opts;
            }),
            py::kw_only(),
            py::arg("to_cuda") = false,
            py::arg("device_index") = 0,
            py::arg("pinned_memory") = false,
            py::arg("non_blocking_dma") = true,
            py::arg("max_invalid_fraction") = 0.0,
            py::arg("track_soft_mask") = false,
            py::arg("rna_mode") = true,
            py::arg("parse_quality") = true,
            py::arg("phred_offset") = 33,
            py::arg("skip_invalid_records") = false,
            py::arg("on_cuda_error") = "fallback"
        )
        .def_readwrite("to_cuda", &FastaLoadOptions::to_cuda)
        .def_property(
            "device_index",
            [](const FastaLoadOptions& o) { return o.device_index; },
            [](FastaLoadOptions& o, int value) {
                FastaLoadOptions candidate = o;
                candidate.device_index = value;
                validate_fasta_load_options(candidate);
                o.device_index = value;
            })
        .def_readwrite("pinned_memory", &FastaLoadOptions::pinned_memory)
        .def_readwrite("non_blocking_dma", &FastaLoadOptions::non_blocking_dma)
        .def_property(
            "max_invalid_fraction",
            [](const FastaLoadOptions& o) { return o.max_invalid_fraction; },
            [](FastaLoadOptions& o, double value) {
                FastaLoadOptions candidate = o;
                candidate.max_invalid_fraction = value;
                validate_fasta_load_options(candidate);
                o.max_invalid_fraction = value;
            })
        .def_readwrite("track_soft_mask", &FastaLoadOptions::track_soft_mask)
        .def_readwrite("rna_mode", &FastaLoadOptions::rna_mode)
        .def_readwrite("parse_quality", &FastaLoadOptions::parse_quality)
        .def_property(
            "phred_offset",
            [](const FastaLoadOptions& o) { return o.phred_offset; },
            [](FastaLoadOptions& o, int value) {
                FastaLoadOptions candidate = o;
                candidate.phred_offset = value;
                validate_fasta_load_options(candidate);
                o.phred_offset = value;
            })
        .def_readwrite("skip_invalid_records", &FastaLoadOptions::skip_invalid_records)
        .def_property(
            "on_cuda_error",
            [](const FastaLoadOptions& o) { return cuda_error_policy_name(o.on_cuda_error); },
            [](FastaLoadOptions& o, const std::string& value) {
                o.on_cuda_error = parse_cuda_error_policy(value);
            },
            "If the GPU is missing or fails while loading: 'fallback' warns and returns every "
            "record on the CPU, 'raise' throws.")
        .def("__repr__", [](const FastaLoadOptions& o) {
            std::ostringstream oss;
            oss << "FastaLoadOptions(to_cuda=" << (o.to_cuda ? "True" : "False")
                << ", device_index=" << o.device_index
                << ", pinned_memory=" << (o.pinned_memory ? "True" : "False")
                << ", non_blocking_dma=" << (o.non_blocking_dma ? "True" : "False")
                << ", max_invalid_fraction=" << o.max_invalid_fraction
                << ", track_soft_mask=" << (o.track_soft_mask ? "True" : "False")
                << ", rna_mode=" << (o.rna_mode ? "True" : "False")
                << ", parse_quality=" << (o.parse_quality ? "True" : "False")
                << ", phred_offset=" << o.phred_offset
                << ", skip_invalid_records=" << (o.skip_invalid_records ? "True" : "False")
                << ", on_cuda_error='" << cuda_error_policy_name(o.on_cuda_error) << "'"
                << ")";
            return oss.str();
        });

    py::class_<GenomicSequence>(m, "GenomicSequence", "Parsed FASTA/FASTQ record.")
        .def_readonly("id", &GenomicSequence::id)
        .def_readonly("comment", &GenomicSequence::comment)
        .def_readonly("length", &GenomicSequence::length)
        .def_readonly("is_fastq", &GenomicSequence::is_fastq)
        .def_readonly("sequence", &GenomicSequence::sequence,
                      "1D `torch.int8` tensor: A=0, C=1, G=2, T/U=3, ambiguous=4, invalid=5.")
        .def_readonly("quality", &GenomicSequence::quality,
                      "1D `torch.uint8` Phred tensor for FASTQ when `parse_quality=True`, else `None`.")
        .def_readonly("ambiguous_count", &GenomicSequence::ambiguous_count)
        .def_readonly("invalid_count", &GenomicSequence::invalid_count)
        .def_readonly("soft_mask", &GenomicSequence::soft_mask,
                      "1D `torch.bool` lowercase mask when `track_soft_mask=True`, else `None`.")
        .def("__len__", [](const GenomicSequence& s) { return s.length; })
        .def("__repr__", [](const GenomicSequence& s) {
            std::ostringstream oss;
            oss << "GenomicSequence(id='" << s.id
                << "', length=" << s.length
                << ", is_fastq=" << (s.is_fastq ? "True" : "False")
                << ", ambiguous_count=" << s.ambiguous_count
                << ", invalid_count=" << s.invalid_count << ")";
            return oss.str();
        });

    m.def(
        "load_fasta_tensors",
        [](const std::filesystem::path& filepath, const FastaLoadOptions& options) {
            return load_fasta_tensors(filepath, options);
        },
        py::arg("filepath"),
        py::arg("options") = FastaLoadOptions{},
        py::call_guard<py::gil_scoped_release>(),
        "Load a plain or `.gz` FASTA/FASTQ file into a list of `GenomicSequence` objects."
    );
}
