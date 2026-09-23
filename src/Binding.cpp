//
// Created by made on 9/11/26.
//
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <pybind11/pybind11.h>
#include "fasta_tensor_loader.hpp"

namespace py = pybind11;

PYBIND11_MODULE(fasta_tensor_loader, m) {
    m.doc() = "FASTA Tensor loader";

    py::class_<FastaLoadOptions>(m, "FastaLoadOptions")
            .def(py::init<>())
            .def_readwrite("to_cuda", &FastaLoadOptions::to_cuda)
            .def_readwrite("device_index", &FastaLoadOptions::device_index)
            .def_readwrite("pinned_memory", &FastaLoadOptions::pinned_memory)
            .def_readwrite("non_blocking_dma", &FastaLoadOptions::non_blocking_dma);

    py::class_<GenomicSequence>(m, "GenomicSequence")
            .def_readonly("id", &GenomicSequence::id)
            .def_readonly("comment", &GenomicSequence::comment)
            .def_readonly("length", &GenomicSequence::length)
            .def_readonly("sequence", &GenomicSequence::sequence);


    m.def(
        "load_fasta_tensors", &load_fasta_tensors,
        py::arg("filepath"),
        py::arg("options") = FastaLoadOptions{},
        py::call_guard<py::gil_scoped_release>()
    );
}
























