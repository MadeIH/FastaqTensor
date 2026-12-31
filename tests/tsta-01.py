import argparse
import sys
import threading
import time
from pathlib import Path

import torch

import fasta_tensor_loader as ftl


def find_fasta_file(target_path: str) -> str:
    """Locate a FASTA or FASTQ file directly or recursively under target_path."""
    path = Path(target_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Test data path does not exist: {target_path}")
    if path.is_file():
        print(f"[+] Using genomic file directly: {path}")
        return str(path)

    extensions = (
        "*.fasta",
        "*.fa",
        "*.fna",
        "*.fasta.gz",
        "*.fa.gz",
        "*.fastq",
        "*.fq",
        "*.fastq.gz",
        "*.fq.gz",
    )

    for ext in extensions:
        found_files = sorted(path.rglob(ext))
        if found_files:
            selected_file = found_files[0]
            print(f"[+] Found genomic file: {selected_file}")
            return str(selected_file)

    raise FileNotFoundError(
        f"No FASTA/FASTQ files ({', '.join(extensions)}) found under: '{path}'"
    )


def test_loader_roundtrip(fasta_path: str, use_cuda: bool = False) -> None:
    try:
        opts = ftl.FastaLoadOptions(
            to_cuda=use_cuda and torch.cuda.is_available(),
            pinned_memory=use_cuda and torch.cuda.is_available(),
            device_index=0,
            non_blocking_dma=True,
        )

        print(f"[+] Loading {fasta_path} via Pybind11 ({opts})...")
        start_time = time.perf_counter()
        results = ftl.load_fasta_tensors(fasta_path, opts)
        if opts.to_cuda:
            torch.cuda.synchronize(opts.device_index)
        elapsed = time.perf_counter() - start_time
        print(f"[+] Loaded {len(results)} records in {elapsed:.4f}s.")

        assert len(results) > 0
        for seq_obj in results:
            tensor = seq_obj.sequence
            assert isinstance(seq_obj.id, str)
            assert isinstance(tensor, torch.Tensor)
            assert tensor.dtype == torch.int8
            assert tensor.is_contiguous()
            assert len(seq_obj) == seq_obj.length == tensor.numel()

            if seq_obj.is_fastq and opts.parse_quality:
                assert isinstance(seq_obj.quality, torch.Tensor)
                assert seq_obj.quality.dtype == torch.uint8
                assert seq_obj.quality.numel() == seq_obj.length

            if opts.to_cuda:
                assert tensor.is_cuda
            elif opts.pinned_memory:
                assert tensor.is_pinned()

        print("[OK] Structure and memory integrity check passed.")
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def test_gil_release(fasta_path: str) -> None:
    opts = ftl.FastaLoadOptions()
    errors = []

    def worker(thread_id: int) -> None:
        try:
            print(f"  [Thread {thread_id}] Loading concurrently in C++...")
            results = ftl.load_fasta_tensors(fasta_path, opts)
            print(f"  [Thread {thread_id}] Finished ({len(results)} records).")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]

    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        raise errors[0]

    total_time = time.perf_counter() - start
    print(f"[OK] Multithreaded concurrency completed in {total_time:.4f}s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integration test script for fasta_tensor_loader.")
    parser.add_argument(
        "--path",
        type=str,
        default=".",
        help="Path to a FASTA/FASTQ file or directory to search (default: current directory).",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="Transfer loaded tensors to CUDA if available.",
    )
    args = parser.parse_args()

    try:
        target_file = find_fasta_file(args.path)
        test_loader_roundtrip(target_file, use_cuda=args.cuda)
        test_gil_release(target_file)
    except Exception as exc:
        print(f"[ERROR] Integration test failed: {exc}", file=sys.stderr)
        sys.exit(1)
