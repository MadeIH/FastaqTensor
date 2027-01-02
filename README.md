# Fasta-Tensor-Loader

C++17 / LibTorch / Pybind11 parser that loads plain or gzip-compressed **FASTA** and **FASTQ** sequences into contiguous PyTorch tensors while releasing the Python GIL.

## Nucleotide Ordinal Encoding (`torch.int8`)

| Symbol(s) | Ordinal | Notes |
| :--- | :---: | :--- |
| `A`, `a` | `0` | Canonical Adenine (`3 - x` gives complement `T/U`) |
| `C`, `c` | `1` | Canonical Cytosine (`3 - x` gives complement `G`) |
| `G`, `g` | `2` | Canonical Guanine (`3 - x` gives complement `C`) |
| `T`, `t` (`U`, `u`) | `3` | Canonical Thymine / RNA Uracil (`rna_mode=True` default; `rna_mode=False` maps `U/u` to `4`) |
| `N, R, Y, S, W, K, M, B, D, H, V` | `4` | Legitimate IUPAC nucleotide ambiguity codes (`ambiguous_count`) |
| Any other byte | `5` | Non-IUPAC byte (`invalid_count`); fails if `> max_invalid_fraction` unless `skip_invalid_records=True` |

## Build & Installation

To ensure C++ ABI compatibility with your active PyTorch installation, build without pip build isolation:

```bash
pip install --no-build-isolation -e ".[dev]"
pytest
```

Inside `nix develop`, the Python environment is read-only and has no `pip`, so a bare `pip` may be one from outside the shell. Create a virtual environment first:

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-build-isolation -e ".[dev]"
python -m pytest
```

For standalone C++ / CMake builds (inside `nix develop` or an environment with LibTorch, pybind11, and zlib):

```bash
cmake -S . -B build -GNinja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Python Usage

```python
import fasta_tensor_loader as ftl

opts = ftl.FastaLoadOptions(
    to_cuda=False,          # Keep dataset tensors on CPU by default
    on_cuda_error="fallback",  # With to_cuda=True: "fallback" to CPU, or "raise"
    track_soft_mask=True,   # Optional bool tensor for lowercase soft-masked bases
    parse_quality=True,     # Decode FASTQ Phred scores into uint8 tensor
)

records = ftl.load_fasta_tensors("reads.fq.gz", opts)
for rec in records:
    seq = rec.sequence      # torch.int8  [length]
    qual = rec.quality      # torch.uint8 [length] for FASTQ when parse_quality=True, else None
```

## Performance & Memory Notes

- **FASTQ Quality Decoding Cost (`parse_quality=True`):** Validating and decoding Phred quality strings is enabled by default for FASTQ inputs. On short-read FASTQ (`200k × 100 bp`), quality decoding adds **~17% parse time** and **doubles per-record tensor memory** (`1 byte/bp` `int8` sequence + `1 byte/bp` `uint8` quality on host or GPU). Set `parse_quality=False` (or `--no-quality` on the CLI) when downstream models only consume nucleotide sequences.
- **CPU & Pinned Memory Defaults:** Both `to_cuda` and `pinned_memory` default to `False` so loading multi-gigabyte corpora neither exhausts GPU VRAM nor page-locks host RAM unintentionally.

## GPU Failure & CPU Fallback

With `to_cuda=True`, if the GPU is missing or fails while loading (for example, out of memory), the loader prints a warning to stderr and returns **every** record on the CPU, never a mix of devices. Check `rec.sequence.device` to see where the data ended up. Use `on_cuda_error="raise"` (or `--on-cuda-error raise`) to stop instead. A `device_index` that does not exist on a working CUDA setup is always an error, and failures after loading are up to the calling code.

## Data Integrity & Format-Level Truncation Limits

### Detected Errors (raises `RuntimeError` / `std::runtime_error`)
- **Gzip corruption & mid-member truncation:** Corrupt deflate streams, CRC32/ISIZE mismatches, and `.gz` files cut mid-stream (`Z_BUF_ERROR` checked on every `gzread` call).
- **Malformed or truncated FASTQ:** `@` records missing `+` or quality lines, `len(quality) != len(sequence)`, extra trailing lines after a quality block, or quality bytes outside `[phred_offset, 126]`.
- **Malformed FASTA, framing & mixed formats:** Empty record identifiers (`>\n`, `@\n`), non-whitespace bytes before/between records (e.g., HTML error pages or head-truncated files), FASTA (`>`) records containing unexpected `+` lines, dangling `>`/`@` headers at EOF, and files mixing FASTA and FASTQ records.

### Inherent Undetectable Truncation Cases
Because of FASTA and RFC 1952 gzip framing rules, three external truncation/corruption shapes cannot be detected by the parser alone and require out-of-band checksums (e.g., `sha256sum` / `md5sum`):
1. **Plain (uncompressed) FASTA cut mid-sequence:** Plain FASTA carries no record length header or trailer checksum; a file truncated cleanly after valid IUPAC bases looks identical to a shorter sequence.
2. **Multi-member / BGZF `.gz` cut at an exact member boundary:** Each gzip member has its own valid header and CRC32/ISIZE trailer, so losing trailing members leaves a syntactically complete `.gz` stream.
3. **Trailing non-gzip garbage after a valid `.gz` stream:** Per RFC 1952, `zlib` stops cleanly at the end of the final valid gzip trailer and ignores trailing non-gzip bytes.
