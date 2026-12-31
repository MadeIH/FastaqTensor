//
// Created by made on 9/11/26.
//
#include <filesystem>
#include <sstream>
#include <string>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
#include "fasta_tensor_loader.hpp"

namespace py = pybind11;

PYBIND11_MODULE(fasta_tensor_loader, m) {
    m.doc() =
        "High-performance FASTA/FASTQ to PyTorch Tensor loader.\n\n"
        "Notes on FASTQ quality overhead and format truncation limits:\n"
        "  - `parse_quality=True` (default) validates and decodes FASTQ Phred scores into a\n"
        "    parallel `uint8` tensor, adding ~17% parse time on short reads and doubling\n"
        "    host/GPU tensor memory for FASTQ. Set `parse_quality=False` when not needed.\n"
        "  - Gzip mid-member truncation, CRC corruption, truncated FASTQ records, '+' lines\n"
        "    inside FASTA records, and mixed FASTA/FASTQ files raise `RuntimeError`.\n"
        "  - Plain uncompressed FASTA cut mid-sequence (with valid IUPAC bytes), multi-member\n"
        "    `.gz` / BGZF cut cleanly between gzip members, and trailing non-gzip bytes after\n"
        "    a complete gzip trailer cannot be detected from file framing alone.";

    py::class_<FastaLoadOptions>(
        m,
        "FastaLoadOptions",
        "Configuration options for `load_fasta_tensors`.\n\n"
        "Note: `parse_quality=True` (default) adds ~17% short-read parse time and doubles\n"
        "per-record tensor memory on FASTQ inputs; disable it when Phred scores are unused."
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
                        bool skip_invalid_records) {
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
            py::arg("skip_invalid_records") = false
        )
        .def_readwrite("to_cuda", &FastaLoadOptions::to_cuda,
                       "Move loaded tensors to CUDA device (default: False).")
        .def_readwrite("device_index", &FastaLoadOptions::device_index,
                       "Target CUDA device index when `to_cuda=True` (default: 0).")
        .def_readwrite("pinned_memory", &FastaLoadOptions::pinned_memory,
                       "Allocate page-locked CUDA host memory when CUDA is available (default: False).")
        .def_readwrite("non_blocking_dma", &FastaLoadOptions::non_blocking_dma,
                       "Use asynchronous host-to-device DMA transfers when `to_cuda=True` (default: True).")
        .def_readwrite("max_invalid_fraction", &FastaLoadOptions::max_invalid_fraction,
                       "Maximum tolerated fraction of non-IUPAC bytes per record in [0.0, 1.0] (default: 0.0).")
        .def_readwrite("track_soft_mask", &FastaLoadOptions::track_soft_mask,
                       "Emit a boolean `soft_mask` tensor marking lowercase input bases (default: False).")
        .def_readwrite("rna_mode", &FastaLoadOptions::rna_mode,
                       "Map RNA Uracil 'U'/'u' to 3 (same slot as 'T') instead of ambiguous 4 (default: True).")
        .def_readwrite("parse_quality", &FastaLoadOptions::parse_quality,
                       "Decode FASTQ Phred quality strings into a `uint8` tensor (default: True). "
                       "Adds ~17% short-read parse time and doubles host/GPU tensor memory on FASTQ.")
        .def_readwrite("phred_offset", &FastaLoadOptions::phred_offset,
                       "ASCII Phred offset, typically 33 (Sanger/Illumina 1.8+) or 64 (default: 33).")
        .def_readwrite("skip_invalid_records", &FastaLoadOptions::skip_invalid_records,
                       "Skip records exceeding `max_invalid_fraction` instead of raising (default: False).")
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
                << ")";
            return oss.str();
        });

    py::class_<GenomicSequence>(m, "GenomicSequence", "Parsed FASTA or FASTQ record and tensors.")
        .def_readonly("id", &GenomicSequence::id)
        .def_readonly("comment", &GenomicSequence::comment)
        .def_readonly("length", &GenomicSequence::length)
        .def_readonly("is_fastq", &GenomicSequence::is_fastq)
        .def_readonly("sequence", &GenomicSequence::sequence,
                      "1D `torch.int8` tensor: A=0, C=1, G=2, T/U=3, ambiguous=4, invalid=5.")
        .def_readonly("quality", &GenomicSequence::quality,
                      "1D `torch.uint8` Phred score tensor for FASTQ when `parse_quality=True`, else `None`.")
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
            return load_fasta_tensors(filepath.string(), options);
        },
        py::arg("filepath"),
        py::arg("options") = FastaLoadOptions{},
        py::call_guard<py::gil_scoped_release>(),
        "Parse a plain or `.gz` FASTA/FASTQ file into a list of `GenomicSequence` objects\n"
        "(releases the Python GIL during C++ I/O and encoding).\n\n"
        "Note: Plain uncompressed FASTA truncated mid-sequence, multi-member `.gz` truncated\n"
        "at an exact member boundary, and trailing non-gzip bytes after a complete gzip member\n"
        "cannot be detected from file framing alone."
    );
}
