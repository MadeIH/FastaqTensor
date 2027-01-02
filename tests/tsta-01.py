from __future__ import annotations

import argparse
import gzip
import sys
import tempfile
import threading
import time
from pathlib import Path

import torch

import fasta_tensor_loader as ftl

GENOMIC_EXTENSIONS = (
    "*.fasta",
    "*.fa",
    "*.fna",
    "*.fasta.gz",
    "*.fa.gz",
    "*.fna.gz",
    "*.fastq",
    "*.fq",
    "*.fastq.gz",
    "*.fq.gz",
)


def find_fasta_file(target_path: str) -> str:
    """Locate a FASTA or FASTQ file directly or recursively under target_path."""
    path = Path(target_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Test data path does not exist: {target_path}")
    if path.is_file():
        print(f"[+] Using genomic file directly: {path}")
        return str(path)

    for ext in GENOMIC_EXTENSIONS:
        found_files = sorted(path.rglob(ext))
        if found_files:
            selected_file = found_files[0]
            print(f"[+] Found genomic file: {selected_file}")
            return str(selected_file)

    raise FileNotFoundError(
        f"No FASTA/FASTQ files ({', '.join(GENOMIC_EXTENSIONS)}) found under: '{path}'"
    )


def write_temp_fixtures(tmp_dir: Path) -> list[str]:
    """Create temporary synthetic FASTA and gzipped FASTQ fixtures."""
    fasta_path = tmp_dir / "synthetic.fa"
    fasta_path.write_text(
        ">contig_0 synthetic\nACGTacgtNRyW\n>contig_1\nTGCAuacg\n",
        encoding="ascii",
    )

    fastq_gz_path = tmp_dir / "synthetic.fq.gz"
    fastq_payload = (
        "@read_0 lane=1\nACGTN\n+\n@>+!~\n"
        "@read_1\ntgca\n+\n+@>I\n"
    ).encode("ascii")
    fastq_gz_path.write_bytes(gzip.compress(fastq_payload))

    return [str(fasta_path), str(fastq_gz_path)]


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


def run_suite(fasta_path: str, use_cuda: bool = False) -> None:
    test_loader_roundtrip(fasta_path, use_cuda=use_cuda)
    test_gil_release(fasta_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integration test script for fasta_tensor_loader.")
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="Path to a FASTA/FASTQ file or directory to search (default: temporary synthetic fixtures).",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="Transfer loaded tensors to CUDA if available.",
    )
    args = parser.parse_args()

    try:
        if args.path is not None:
            run_suite(find_fasta_file(args.path), use_cuda=args.cuda)
        else:
            with tempfile.TemporaryDirectory() as tmp_dir:
                print(f"[+] No --path specified; generating synthetic fixtures in {tmp_dir}")
                for fixture_path in write_temp_fixtures(Path(tmp_dir)):
                    run_suite(fixture_path, use_cuda=args.cuda)
    except Exception as exc:
        print(f"[ERROR] Integration test failed: {exc}", file=sys.stderr)
        sys.exit(1)
