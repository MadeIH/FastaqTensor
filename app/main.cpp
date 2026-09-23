//
// Created by made on 9/10/26.
//
#include "fasta_tensor_loader.hpp"

#include <chrono>
#include <iostream>

int main(int argc, char** argv) {
    try {
        std::string filepath = "/home/made/Downloads/genome_chr2.fasta";

        std::cout << "[+] Processing FASTA file: " << filepath << "\n";
        auto start_time = std::chrono::high_resolution_clock::now();

        FastaLoadOptions options{
            .to_cuda = true,
            .device_index = 0,
            .pinned_memory = true,
            .non_blocking_dma = true
        };
        std::vector<GenomicSequence> contigs = load_fasta_tensors(filepath, options);

        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> elapsed_ms = end_time - start_time;

        std::cout << "Successfully mapped FASTA to tensor." << std::endl;
        std::cout << "Tensor Shape: " << contigs[0].sequence.sizes() << std::endl;
        std::cout << " -> Contigs detected: " << contigs.size() << "\n";
        std::cout << "Device: " << contigs[0].sequence.device() << std::endl;
        std::cout << "Data Type: " << contigs[0].sequence.dtype() << std::endl;
        std::cout << "Execution Time: " << elapsed_ms.count() << " ms" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Fatal Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}