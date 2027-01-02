"""Inspect, weigh and validate the tensors produced by fasta_tensor_loader (single file).

Generated from `tests/tsta-02.py` and the modules in `tests/tsta_02/`: edit those instead.

Without --path it runs on two synthetic datasets (assembly-like FASTA and short-read FASTQ).
Exit code: 0 when no check fails, 1 when a check fails, 2 on invalid input.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

import fasta_tensor_loader as ftl

# ========================================================================================
# Nucleotide encoding contract, written from the README table.
#
# It deliberately does not reuse the C++ lookup table: the validation checks compare the
# loader against this independent definition.
# ========================================================================================

CODE_AMBIGUOUS = 4
CODE_INVALID = 5
CODE_COUNT = 6
SYMBOLS = "ACGTN?"

_CANONICAL = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}
_AMBIGUOUS = "NRYSWKMBDHV"
_IUPAC = b"ACGTURYSWKMBDHVN"
_IUPAC_COMPLEMENT = b"TGCAAYRSWMKVHDBN"


def _build_table() -> bytes:
    table = bytearray([CODE_INVALID] * 256)
    for symbol, code in _CANONICAL.items():
        table[ord(symbol)] = table[ord(symbol.lower())] = code
    for symbol in _AMBIGUOUS:
        table[ord(symbol)] = table[ord(symbol.lower())] = CODE_AMBIGUOUS
    return bytes(table)


ENCODING_TABLE = _build_table()
COMPLEMENT_TABLE = bytes.maketrans(
    _IUPAC + _IUPAC.lower(), _IUPAC_COMPLEMENT + _IUPAC_COMPLEMENT.lower()
)
LOWERCASE_TABLE = bytes(int(ord("a") <= value <= ord("z")) for value in range(256))


def bytes_to_tensor(raw: bytes, dtype: torch.dtype) -> torch.Tensor:
    """Copy raw bytes into a 1-D tensor of a one-byte dtype."""
    if not raw:
        return torch.empty(0, dtype=dtype)
    return torch.frombuffer(bytearray(raw), dtype=dtype)


def encode(bases: bytes) -> torch.Tensor:
    return bytes_to_tensor(bases.translate(ENCODING_TABLE), torch.int8)


def decode(codes: torch.Tensor) -> str:
    """Render codes as text. IUPAC ambiguity codes all collapse to 'N'."""
    return "".join(SYMBOLS[code] for code in codes.tolist())


def reverse_complement(codes: torch.Tensor) -> torch.Tensor:
    """Reverse-complement in tensor space through the documented `3 - x` rule."""
    return torch.where(codes < CODE_AMBIGUOUS, 3 - codes, codes).flip(0)


# ========================================================================================
# Pure-Python FASTA/FASTQ parser used as an independent oracle.
#
# It expects well-formed input. Rejecting malformed files is the C++ loader's job and is
# covered by `test_fasta_tensor_loader.py` and `test_parser_core.cpp`.
# ========================================================================================

_GZIP_MAGIC = b"\x1f\x8b"
_UTF8_BOM = b"\xef\xbb\xbf"
_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class ReferenceRecord:
    id: str
    comment: str
    bases: bytes
    quality: bytes
    is_fastq: bool


def _open_binary(path: Path) -> BinaryIO:
    with path.open("rb") as stream:
        is_gzip = stream.read(2) == _GZIP_MAGIC
    return gzip.open(path, "rb") if is_gzip else path.open("rb")


def decompressed_size(path: Path) -> int:
    with _open_binary(path) as stream:
        return sum(len(chunk) for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""))


def _split_header(line: bytes) -> Tuple[str, str]:
    header = line[1:].decode("utf-8")
    fields = header.split(maxsplit=1)
    identifier = fields[0] if fields else ""
    return identifier, header[len(identifier) + 1:]


def _parse_fasta(lines: Iterator[bytes], header: bytes) -> Iterator[ReferenceRecord]:
    chunks: List[bytes] = []
    for line in lines:
        if line.startswith(b">"):
            yield ReferenceRecord(*_split_header(header), b"".join(chunks), b"", False)
            header, chunks = line, []
        else:
            chunks.append(line)
    yield ReferenceRecord(*_split_header(header), b"".join(chunks), b"", False)


def _parse_fastq(lines: Iterator[bytes], header: bytes) -> Iterator[ReferenceRecord]:
    while header:
        chunks: List[bytes] = []
        for line in lines:
            if line.startswith(b"+"):
                break
            chunks.append(line)
        bases = b"".join(chunks)

        # Quality may legally start with '@' or '+', so it is delimited by length only.
        quality = b""
        while len(quality) < len(bases):
            quality += next(lines)
        yield ReferenceRecord(*_split_header(header), bases, quality, True)
        header = next((line for line in lines if line), b"")


def iter_reference_records(path: Path) -> Iterator[ReferenceRecord]:
    """Yield every record in file order, including records with an empty sequence."""
    with _open_binary(path) as stream:
        lines = (line.rstrip(b"\r\n") for line in stream)
        header = next((line for line in lines if line), b"")
        if header.startswith(_UTF8_BOM):
            header = header[len(_UTF8_BOM):]
        if header.startswith(b">"):
            yield from _parse_fasta(lines, header)
        elif header.startswith(b"@"):
            yield from _parse_fastq(lines, header)
        else:
            raise ValueError(f"Not a FASTA/FASTQ file: {path}")


# ========================================================================================
# Input selection: user-provided files or deterministic synthetic datasets.
# ========================================================================================

GENOMIC_SUFFIXES = tuple(
    suffix + compression
    for suffix in (".fasta", ".fa", ".fna", ".fastq", ".fq")
    for compression in ("", ".gz")
)

_FASTA_SEED = 1
_FASTQ_SEED = 2
_LINE_WIDTH = 80
_CONTIG_LENGTHS = (2_000_000, 750_000, 200_000, 40_000)
_READ_COUNT = 20_000
_READ_LENGTH = 150
_MAX_PHRED = 40


def find_genomic_file(target: str) -> Path:
    """Return the file itself, or the first genomic file (sorted) under a directory."""
    path = Path(target).resolve()
    if path.is_file():
        return path
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")
    matches = sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.name.lower().endswith(GENOMIC_SUFFIXES)
    )
    if not matches:
        raise FileNotFoundError(f"No FASTA/FASTQ files found under: {path}")
    return matches[0]


def _synthetic_contig(rng: random.Random, length: int) -> str:
    """Random contig with one assembly gap (N run) and one soft-masked repeat."""
    bases = "".join(rng.choices("ACGT", weights=(30, 20, 20, 30), k=length))
    gap, repeat, span = length // 4, length // 2, length // 20
    return (
        bases[:gap] + "N" * span + bases[gap + span:repeat]
        + bases[repeat:repeat + span].lower() + bases[repeat + span:]
    )


def write_synthetic_fasta(path: Path) -> Path:
    """Assembly-like profile: few long records, line-wrapped, uncompressed."""
    rng = random.Random(_FASTA_SEED)
    with path.open("w", encoding="ascii", newline="\n") as stream:
        for index, length in enumerate(_CONTIG_LENGTHS):
            contig = _synthetic_contig(rng, length)
            stream.write(f">contig_{index} synthetic length={length}\n")
            for start in range(0, length, _LINE_WIDTH):
                stream.write(contig[start:start + _LINE_WIDTH] + "\n")
    return path


def write_synthetic_fastq(path: Path) -> Path:
    """Short-read profile: many small records, quality decaying along the read, gzipped."""
    rng = random.Random(_FASTQ_SEED)
    with gzip.open(path, "wt", encoding="ascii", compresslevel=1, newline="\n") as stream:
        for index in range(_READ_COUNT):
            bases = "".join(rng.choices("ACGTN", weights=(30, 20, 20, 30, 0.2), k=_READ_LENGTH))
            quality = "".join(
                chr(33 + max(2, _MAX_PHRED - position // 10 - rng.randrange(8)))
                for position in range(_READ_LENGTH)
            )
            stream.write(f"@read_{index} lane=1\n{bases}\n+\n{quality}\n")
    return path


def write_synthetic_datasets(directory: Path) -> List[Path]:
    return [
        write_synthetic_fasta(directory / "synthetic_assembly.fa"),
        write_synthetic_fastq(directory / "synthetic_reads.fq.gz"),
    ]


# ========================================================================================
# Concatenated corpus layout: one tensor per track plus record offsets.
# ========================================================================================

@dataclass(frozen=True)
class PackedCorpus:
    ids: List[str]
    offsets: torch.Tensor  # int64 [records + 1]; record i spans offsets[i]:offsets[i + 1]
    sequence: torch.Tensor
    quality: Optional[torch.Tensor]

    @property
    def nbytes(self) -> int:
        tracks = (self.offsets, self.sequence, self.quality)
        return sum(track.nbytes for track in tracks if track is not None)


def pack_records(records: Sequence) -> PackedCorpus:
    lengths = torch.tensor([0] + [record.length for record in records], dtype=torch.int64)
    has_quality = records[0].quality is not None
    return PackedCorpus(
        ids=[record.id for record in records],
        offsets=lengths.cumsum(0),
        sequence=torch.cat([record.sequence for record in records]).cpu(),
        quality=torch.cat([record.quality for record in records]).cpu() if has_quality else None,
    )


def save_corpus(corpus: PackedCorpus, path: Path) -> int:
    """Serialize the corpus and return its size on disk in bytes."""
    torch.save(vars(corpus), path)
    return path.stat().st_size


def load_corpus(path: Path) -> PackedCorpus:
    return PackedCorpus(**torch.load(path, weights_only=True))


# ========================================================================================
# How much the generated tensors weigh, and what the alternatives would weigh.
# ========================================================================================

# Bytes per base of common model-input representations.
REPRESENTATIONS = {
    "2-bit packed (ACGT only, no N)": 0.25,
    "int8 ordinal (this loader)": 1.0,
    "int32 token ids (nn.Embedding)": 4.0,
    "int64 token ids (nn.Embedding)": 8.0,
    "one-hot float32 (4 channels)": 16.0,
}


# Below this count, fixed process costs dominate and a per-record figure is meaningless.
_MIN_RECORDS_FOR_OVERHEAD = 1000


@dataclass(frozen=True)
class Footprint:
    file_bytes: int
    decompressed_bytes: int
    records: int
    bases: int
    sequence_bytes: int
    quality_bytes: int
    largest_record_bytes: int
    serialized_bytes: int
    resident_bytes: Optional[int] = None  # Real RAM growth, None when not measurable.
    peak_bytes: Optional[int] = None

    @property
    def tensor_bytes(self) -> int:
        return self.sequence_bytes + self.quality_bytes

    @property
    def overhead_bytes_per_record(self) -> Optional[float]:
        if self.resident_bytes is None or self.records < _MIN_RECORDS_FOR_OVERHEAD:
            return None
        return (self.resident_bytes - self.tensor_bytes) / self.records


@dataclass(frozen=True)
class ContextUsage:
    context_length: int
    windows_per_record: int  # One record per window, tail padded.
    windows_packed: int      # Records concatenated back to back.
    utilization_per_record: float
    utilization_packed: float


def _storage_bytes(tensor: Optional[torch.Tensor]) -> int:
    return 0 if tensor is None else tensor.untyped_storage().nbytes()


def measure_footprint(
    path: Path, records: Sequence, serialized_bytes: int, ram: Optional[Dict[str, int]]
) -> Footprint:
    sequence = [_storage_bytes(record.sequence) for record in records]
    quality = [_storage_bytes(record.quality) for record in records]
    return Footprint(
        file_bytes=path.stat().st_size,
        decompressed_bytes=decompressed_size(path),
        records=len(records),
        bases=sum(record.length for record in records),
        sequence_bytes=sum(sequence),
        quality_bytes=sum(quality),
        largest_record_bytes=max(s + q for s, q in zip(sequence, quality)),
        serialized_bytes=serialized_bytes,
        **(ram or {}),
    )


def compare_representations(bases: int) -> Dict[str, int]:
    return {name: math.ceil(bases * width) for name, width in REPRESENTATIONS.items()}


def measure_context_usage(lengths: List[int], context_length: int) -> ContextUsage:
    """Count the fixed-size windows needed at one token per base."""
    total = sum(lengths)
    per_record = sum(math.ceil(length / context_length) for length in lengths)
    packed = math.ceil(total / context_length)
    return ContextUsage(
        context_length=context_length,
        windows_per_record=per_record,
        windows_packed=packed,
        utilization_per_record=total / (per_record * context_length),
        utilization_packed=total / (packed * context_length),
    )


# ========================================================================================
# Real RAM cost of loading a file, measured in a fresh child process.
#
# A child is required: in a warm process the allocator reuses freed pages and the growth of
# the resident set no longer reflects what the tensors cost.
# ========================================================================================

_STATUS = Path("/proc/self/status")
_CLEAR_REFS = Path("/proc/self/clear_refs")
_RESET_PEAK = "5"
_RAM_PROBE_FLAG = "--internal-ram-probe"


def _status_bytes(field: str) -> int:
    for line in _STATUS.read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) * 1024
    raise KeyError(field)


def _measure_in_this_process(path: str, phred_offset: int) -> Dict[str, int]:
    options = ftl.FastaLoadOptions(phred_offset=phred_offset)
    _CLEAR_REFS.write_text(_RESET_PEAK)
    baseline = _status_bytes("VmRSS")
    records = ftl.load_fasta_tensors(path, options)
    usage = {
        "resident_bytes": _status_bytes("VmRSS") - baseline,
        "peak_bytes": _status_bytes("VmHWM") - baseline,
    }
    del records
    return usage


def measure_ram(path: Path, phred_offset: int) -> Optional[Dict[str, int]]:
    """Return resident/peak growth in bytes, or None where /proc is unavailable."""
    if not (_STATUS.exists() and _CLEAR_REFS.exists()):
        return None
    search_path = [entry for entry in sys.path if entry]
    child = subprocess.run(
        [sys.executable, __file__, _RAM_PROBE_FLAG, str(path), str(phred_offset)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(search_path)},
        capture_output=True,
        text=True,
    )
    if child.returncode != 0:
        raise RuntimeError(f"RAM probe failed ({child.returncode}): {child.stderr.strip()}")
    return json.loads(child.stdout)


# ========================================================================================
# Standard bioinformatics QC metrics computed directly on the generated tensors.
# ========================================================================================

@dataclass(frozen=True)
class QualityMetrics:
    mean_phred: float
    effective_phred: float  # Phred of the mean error probability.
    q20_fraction: float
    q30_fraction: float
    min_phred: int
    max_phred: int


@dataclass(frozen=True)
class GenomicMetrics:
    file_format: str
    records: int
    bases: int
    min_length: int
    mean_length: float
    max_length: int
    n50: int
    l50: int
    gc_fraction: float  # Over canonical bases only.
    composition: Dict[str, int]
    quality: Optional[QualityMetrics]


def _n50_l50(lengths: List[int]):
    half, covered = sum(lengths) / 2, 0
    for rank, length in enumerate(sorted(lengths, reverse=True), start=1):
        covered += length
        if covered >= half:
            return length, rank
    raise ValueError("N50 requires at least one record")


def base_counts(codes: torch.Tensor) -> List[int]:
    return torch.bincount(codes, minlength=CODE_COUNT).tolist()


def gc_fraction(counts: Sequence[int]) -> float:
    canonical = sum(counts[:4])
    return (counts[1] + counts[2]) / canonical if canonical else 0.0


def measure_quality(quality: torch.Tensor) -> QualityMetrics:
    histogram = torch.bincount(quality).double()
    scores = torch.arange(len(histogram), dtype=torch.float64)
    share = histogram / histogram.sum()
    mean_error = (share * 10 ** (-scores / 10)).sum()
    return QualityMetrics(
        mean_phred=float((share * scores).sum()),
        effective_phred=float(-10 * torch.log10(mean_error)),
        q20_fraction=float(share[20:].sum()),
        q30_fraction=float(share[30:].sum()),
        min_phred=int(quality.min()),
        max_phred=int(quality.max()),
    )


def measure_genomics(
    records: Sequence, sequence: torch.Tensor, quality: Optional[torch.Tensor]
) -> GenomicMetrics:
    """`sequence` and `quality` are the concatenated tracks of `records`."""
    lengths = [record.length for record in records]
    counts = base_counts(sequence)
    n50, l50 = _n50_l50(lengths)
    return GenomicMetrics(
        file_format="FASTQ" if records[0].is_fastq else "FASTA",
        records=len(records),
        bases=sum(lengths),
        min_length=min(lengths),
        mean_length=sum(lengths) / len(lengths),
        max_length=max(lengths),
        n50=n50,
        l50=l50,
        gc_fraction=gc_fraction(counts),
        composition=dict(zip(SYMBOLS, counts)),
        quality=None if quality is None else measure_quality(quality),
    )


# ========================================================================================
# Throughput and GIL-release measurements.
# ========================================================================================

_HEARTBEAT_SECONDS = 0.0005


@dataclass(frozen=True)
class Throughput:
    repeats: int
    median_seconds: float
    megabases_per_second: float
    records_per_second: float
    speedup_vs_python: float


@dataclass(frozen=True)
class GilProbe:
    load_seconds: float
    longest_stall_seconds: float  # Longest time other Python threads were frozen.


def _median_seconds(action: Callable[[], object], repeats: int) -> float:
    samples: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def _load_with_python(path: Path) -> list:
    """Equivalent work without the C++ extension: parse, encode and build tensors."""
    return [
        (encode(record.bases), bytes_to_tensor(record.quality, torch.uint8))
        for record in iter_reference_records(path)
    ]


def measure_throughput(
    load: Callable[[], object], path: Path, records: int, bases: int, repeats: int
) -> Throughput:
    seconds = _median_seconds(load, repeats)
    python_seconds = _median_seconds(lambda: _load_with_python(path), repeats)
    return Throughput(
        repeats=repeats,
        median_seconds=seconds,
        megabases_per_second=bases / 1e6 / seconds,
        records_per_second=records / seconds,
        speedup_vs_python=python_seconds / seconds,
    )


def probe_gil(load: Callable[[], object]) -> GilProbe:
    """Run `load` in a worker while this thread ticks; a held GIL stops the ticks."""
    outcome: dict = {}

    def worker() -> None:
        start = time.perf_counter()
        try:
            outcome["records"] = load()
        except Exception as exc:
            outcome["error"] = exc
        outcome["seconds"] = time.perf_counter() - start

    thread = threading.Thread(target=worker)
    longest, last_tick = 0.0, time.perf_counter()
    thread.start()
    while thread.is_alive():
        time.sleep(_HEARTBEAT_SECONDS)
        now = time.perf_counter()
        longest, last_tick = max(longest, now - last_tick), now
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return GilProbe(load_seconds=outcome["seconds"], longest_stall_seconds=longest)


# ========================================================================================
# Validation checks: is the generated tensor a faithful, usable copy of the input file?
#
# Every check returns its own `CheckResult`. FAIL means the tensors cannot be trusted, WARN
# flags something the user should know about, SKIP means the check does not apply.
# ========================================================================================

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"

_CONCURRENT_LOADS = 4
_MIN_GIL_PROBE_SECONDS = 0.02
_MAX_GIL_STALL_FRACTION = 0.5
_PAD_CODE = CODE_COUNT  # First free id: 4 (N) and 5 (invalid) already carry meaning.
_MODEL_BATCH_RECORDS = 8
_EMBEDDING_DIM = 8
_PHRED64_MIN_ASCII = 64
_PHRED33_ILLUMINA_MAX_ASCII = 74
_CRASH_SNIPPET = (
    "import sys, fasta_tensor_loader as ftl; "
    "ftl.load_fasta_tensors(sys.argv[1])[0].sequence"
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    detail: str


@dataclass(frozen=True)
class CheckInputs:
    records: Sequence                   # Tensors under test, default options.
    masked_records: Sequence            # Same file, second load with track_soft_mask=True.
    reference: List[ReferenceRecord]    # Independent parse, empty sequences excluded.
    empty_records: int                  # Records in the file that have no sequence.
    packed: PackedCorpus
    reloaded: PackedCorpus              # `packed` after a save/load round trip.
    quality_metrics: Optional[QualityMetrics]
    phred_offset: int
    context_length: int
    gil: GilProbe
    load: Callable[[], Sequence]


def _first_mismatch(pairs) -> Optional[str]:
    """`pairs` yields (record id, matches). Return the first id that does not match."""
    return next((record_id for record_id, matches in pairs if not matches), None)


def _verdict(name: str, mismatch: Optional[str], success: str) -> CheckResult:
    if mismatch is None:
        return CheckResult(name, PASS, success)
    return CheckResult(name, FAIL, f"first mismatch at record '{mismatch}'")


def _same_track(left: Optional[torch.Tensor], right: Optional[torch.Tensor]) -> bool:
    if left is None or right is None:
        return left is right
    return torch.equal(left, right)


def _same_records(left: Sequence, right: Sequence) -> bool:
    return len(left) == len(right) and all(
        a.id == b.id and _same_track(a.sequence, b.sequence) and _same_track(a.quality, b.quality)
        for a, b in zip(left, right)
    )


def check_structure(inputs: CheckInputs) -> CheckResult:
    def is_valid(record) -> bool:
        tracks = [(record.sequence, torch.int8)]
        if record.is_fastq:
            tracks.append((record.quality, torch.uint8))
        return len(record) == record.length and all(
            isinstance(track, torch.Tensor)
            and track.dtype == dtype
            and track.shape == (record.length,)
            and track.is_contiguous()
            and track.untyped_storage().nbytes() == record.length
            for track, dtype in tracks
        )

    mismatch = _first_mismatch((record.id, is_valid(record)) for record in inputs.records)
    return _verdict("tensor structure", mismatch, "1-D, contiguous, 1 byte/base, no slack")


def check_record_parity(inputs: CheckInputs) -> CheckResult:
    name = "record parity"
    expected = [(record.id, record.comment) for record in inputs.reference]
    if [(record.id, record.comment) for record in inputs.records] != expected:
        return CheckResult(
            name, FAIL,
            f"headers differ: loader={len(inputs.records)} reference={len(expected)} records",
        )
    if inputs.empty_records:
        return CheckResult(
            name, WARN, f"{inputs.empty_records} empty record(s) silently dropped by the loader"
        )
    return CheckResult(name, PASS, f"{len(expected)} headers match, in file order")


def check_unique_ids(inputs: CheckInputs) -> CheckResult:
    duplicates = len(inputs.records) - len({record.id for record in inputs.records})
    if duplicates:
        return CheckResult("unique ids", WARN, f"{duplicates} repeated id(s): unsafe as dict keys")
    return CheckResult("unique ids", PASS, "no repeated identifiers")


def check_sequence_fidelity(inputs: CheckInputs) -> CheckResult:
    mismatch = _first_mismatch(
        (expected.id, torch.equal(actual.sequence.cpu(), encode(expected.bases)))
        for actual, expected in zip(inputs.records, inputs.reference)
    )
    return _verdict("sequence fidelity", mismatch, "every base equals the independent parse")


def check_quality_fidelity(inputs: CheckInputs) -> CheckResult:
    name = "quality fidelity"
    if not inputs.records[0].is_fastq:
        return CheckResult(name, SKIP, "FASTA has no qualities")
    mismatch = _first_mismatch(
        (
            expected.id,
            torch.equal(
                actual.quality.cpu(),
                bytes_to_tensor(expected.quality, torch.uint8) - inputs.phred_offset,
            ),
        )
        for actual, expected in zip(inputs.records, inputs.reference)
    )
    return _verdict(name, mismatch, "every Phred score equals the independent parse")


def check_soft_mask(inputs: CheckInputs) -> CheckResult:
    mismatch = _first_mismatch(
        (
            expected.id,
            torch.equal(
                actual.soft_mask.cpu(),
                bytes_to_tensor(expected.bases.translate(LOWERCASE_TABLE), torch.bool),
            ),
        )
        for actual, expected in zip(inputs.masked_records, inputs.reference)
    )
    return _verdict("soft mask", mismatch, "lowercase (repeat-masked) bases preserved")


def check_counters(inputs: CheckInputs) -> CheckResult:
    mismatch = _first_mismatch(
        (
            record.id,
            record.ambiguous_count == int((record.sequence == CODE_AMBIGUOUS).sum())
            and record.invalid_count == int((record.sequence == CODE_INVALID).sum()),
        )
        for record in inputs.records
    )
    return _verdict("ambiguity counters", mismatch, "metadata agrees with tensor contents")


def check_reverse_complement(inputs: CheckInputs) -> CheckResult:
    mismatch = _first_mismatch(
        (
            expected.id,
            torch.equal(
                reverse_complement(actual.sequence.cpu()),
                encode(expected.bases.translate(COMPLEMENT_TABLE)[::-1]),
            ),
        )
        for actual, expected in zip(inputs.records, inputs.reference)
    )
    return _verdict("reverse complement", mismatch, "`3 - x` matches IUPAC complementation")


def check_determinism(inputs: CheckInputs) -> CheckResult:
    same = _same_records(inputs.records, inputs.masked_records)
    detail = "second load is identical" if same else "two loads of the same file differ"
    return CheckResult("determinism", PASS if same else FAIL, detail)


def check_concurrent_loads(inputs: CheckInputs) -> CheckResult:
    with ThreadPoolExecutor(max_workers=_CONCURRENT_LOADS) as pool:
        futures = [pool.submit(inputs.load) for _ in range(_CONCURRENT_LOADS)]
        corrupted = sum(not _same_records(inputs.records, f.result()) for f in futures)
    if corrupted:
        return CheckResult(
            "concurrent loads", FAIL, f"{corrupted}/{_CONCURRENT_LOADS} threads got other data"
        )
    return CheckResult("concurrent loads", PASS, f"{_CONCURRENT_LOADS} threads, identical data")


def check_gil_release(inputs: CheckInputs) -> CheckResult:
    name = "GIL release"
    probe = inputs.gil
    if probe.load_seconds < _MIN_GIL_PROBE_SECONDS:
        return CheckResult(name, SKIP, "file loads too fast to measure")
    stall = probe.longest_stall_seconds / probe.load_seconds
    detail = f"longest stall of other threads: {stall:.0%} of the load"
    return CheckResult(name, PASS if stall <= _MAX_GIL_STALL_FRACTION else FAIL, detail)


def check_serialization(inputs: CheckInputs) -> CheckResult:
    before, after = inputs.packed, inputs.reloaded
    same = (
        before.ids == after.ids
        and torch.equal(before.offsets, after.offsets)
        and torch.equal(before.sequence, after.sequence)
        and _same_track(before.quality, after.quality)
    )
    detail = "torch.save/load is lossless" if same else "reloaded corpus differs"
    return CheckResult("serialization", PASS if same else FAIL, detail)


def check_model_ready(inputs: CheckInputs) -> CheckResult:
    """Collate a padded batch and run one embedding forward/backward pass."""
    name = "model ready"
    windows = [
        record.sequence[: inputs.context_length]
        for record in inputs.records[:_MODEL_BATCH_RECORDS]
    ]
    # Embedding layers reject int8, so a batch must be widened just before the model.
    batch = torch.nn.utils.rnn.pad_sequence(
        windows, batch_first=True, padding_value=_PAD_CODE
    ).long()
    embedding = torch.nn.Embedding(
        CODE_COUNT + 1, _EMBEDDING_DIM, padding_idx=_PAD_CODE, device=batch.device
    )
    embedding(batch).square().sum().backward()

    gradient = embedding.weight.grad
    is_usable = (
        int((batch != _PAD_CODE).sum()) == sum(len(window) for window in windows)
        and bool(gradient.isfinite().all())
        and bool(gradient[batch.unique()[0]].any())
        and not bool(gradient[_PAD_CODE].any())
    )
    detail = f"batch {tuple(batch.shape)} ran forward/backward after .long(), pad id {_PAD_CODE}"
    return CheckResult(name, PASS if is_usable else FAIL, detail)


def check_phred_offset(inputs: CheckInputs) -> CheckResult:
    name = "Phred offset"
    metrics = inputs.quality_metrics
    if metrics is None:
        return CheckResult(name, SKIP, "FASTA has no qualities")
    lowest = metrics.min_phred + inputs.phred_offset
    highest = metrics.max_phred + inputs.phred_offset
    looks_like_phred64 = (
        lowest >= _PHRED64_MIN_ASCII and highest > _PHRED33_ILLUMINA_MAX_ASCII
    )
    if inputs.phred_offset == 33 and looks_like_phred64:
        return CheckResult(name, WARN, "scores look like Phred+64: retry with --phred-offset 64")
    return CheckResult(name, PASS, f"range Q{metrics.min_phred}-Q{metrics.max_phred} is plausible")


def check_standalone_import(path: Path) -> CheckResult:
    """The loader must not crash the interpreter when `torch` was not imported first."""
    name = "standalone import"
    child = subprocess.run(
        [sys.executable, "-c", _CRASH_SNIPPET, str(path)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)},
        capture_output=True,
    )
    if child.returncode:
        return CheckResult(
            name, FAIL,
            f"process died (exit {child.returncode}) reading `.sequence` "
            "without importing torch first",
        )
    return CheckResult(name, PASS, "works without importing torch first")


ALL_CHECKS: Tuple[Callable[[CheckInputs], CheckResult], ...] = (
    check_structure,
    check_record_parity,
    check_unique_ids,
    check_sequence_fidelity,
    check_quality_fidelity,
    check_soft_mask,
    check_counters,
    check_reverse_complement,
    check_phred_offset,
    check_determinism,
    check_concurrent_loads,
    check_gil_release,
    check_serialization,
    check_model_ready,
)


def run_checks(inputs: CheckInputs) -> List[CheckResult]:
    """Run every check. A crashing check is a failure and does not hide the others."""
    results = []
    for check in ALL_CHECKS:
        try:
            results.append(check(inputs))
        except Exception as exc:
            results.append(CheckResult(check.__name__, FAIL, f"{type(exc).__name__}: {exc}"))
    return results


# ========================================================================================
# Orchestrates one full analysis: load, measure and validate a single file.
# ========================================================================================

@dataclass(frozen=True)
class AnalysisSettings:
    to_cuda: bool = False
    phred_offset: int = 33
    context_length: int = 1024
    repeats: int = 3


@dataclass(frozen=True)
class Analysis:
    path: Path
    records: Sequence
    genomics: GenomicMetrics
    footprint: Footprint
    context: ContextUsage
    throughput: Throughput
    checks: List[CheckResult]


def _load(path: Path, settings: AnalysisSettings, track_soft_mask: bool = False) -> Sequence:
    options = ftl.FastaLoadOptions(
        to_cuda=settings.to_cuda,
        pinned_memory=settings.to_cuda,
        phred_offset=settings.phred_offset,
        track_soft_mask=track_soft_mask,
    )
    records = ftl.load_fasta_tensors(path, options)
    if settings.to_cuda:
        torch.cuda.synchronize(options.device_index)
    return records


def analyze_file(
    path: Path, settings: AnalysisSettings, tensor_output: Optional[Path] = None
) -> Analysis:
    """Analyze `path`; the packed corpus is kept only when `tensor_output` is given."""
    def load() -> Sequence:
        return _load(path, settings)

    records = load()
    packed = pack_records(records)
    genomics = measure_genomics(records, packed.sequence, packed.quality)

    with tempfile.TemporaryDirectory() as scratch:
        corpus_path = tensor_output or Path(scratch) / "corpus.pt"
        serialized_bytes = save_corpus(packed, corpus_path)
        reloaded = load_corpus(corpus_path)

    parsed = list(iter_reference_records(path))
    reference = [record for record in parsed if record.bases]
    checks = run_checks(CheckInputs(
        records=records,
        masked_records=_load(path, settings, track_soft_mask=True),
        reference=reference,
        empty_records=len(parsed) - len(reference),
        packed=packed,
        reloaded=reloaded,
        quality_metrics=genomics.quality,
        phred_offset=settings.phred_offset,
        context_length=settings.context_length,
        gil=probe_gil(load),
        load=load,
    ))
    checks.append(check_standalone_import(path))

    return Analysis(
        path=path,
        records=records,
        genomics=genomics,
        footprint=measure_footprint(
            path, records, serialized_bytes, measure_ram(path, settings.phred_offset)
        ),
        context=measure_context_usage(
            [record.length for record in records], settings.context_length
        ),
        throughput=measure_throughput(
            load, path, genomics.records, genomics.bases, settings.repeats
        ),
        checks=checks,
    )


# ========================================================================================
# Console and JSON rendering of an `Analysis`.
# ========================================================================================

_LABEL_WIDTH = 34


def format_bytes(count: Optional[float]) -> str:
    if count is None:
        return "n/a"
    value = float(count)
    for unit in ("B", "KiB", "MiB"):
        if abs(value) < 1024:
            return f"{value:,.0f} B" if unit == "B" else f"{value:,.2f} {unit}"
        value /= 1024
    return f"{value:,.2f} GiB"


def _row(label: str, value: str) -> str:
    return f"  {label:<{_LABEL_WIDTH}} {value}"


def _preview_section(analysis: Analysis, bases: int) -> List[str]:
    record = analysis.records[0]
    sequence = record.sequence
    window = sequence[:bases]
    lines = [
        "[1] Generated tensor (first record)",
        _row("id", record.id),
        _row("shape / dtype / device",
             f"{tuple(sequence.shape)} / {sequence.dtype} / {sequence.device}"),
        _row(f"decoded first {len(window)} bases", decode(window)),
        _row("sequence tensor", str(window.tolist())),
    ]
    if record.quality is not None:
        lines.append(_row("quality tensor (Phred)", str(record.quality[:bases].tolist())))
    return lines


def _weight_section(analysis: Analysis) -> List[str]:
    weight = analysis.footprint
    total = weight.tensor_bytes
    lines = [
        "[2] Tensor weight",
        _row("sequence tensors", format_bytes(weight.sequence_bytes)),
        _row("quality tensors", format_bytes(weight.quality_bytes)),
        _row("TOTAL tensor data",
             f"{format_bytes(total)} ({total:,} bytes, {total / weight.bases:.2f} bytes/base)"),
        _row("largest single record", format_bytes(weight.largest_record_bytes)),
        _row("input file on disk",
             f"{format_bytes(weight.file_bytes)} (tensor is {total / weight.file_bytes:.2f}x)"),
        _row("input file decompressed",
             f"{format_bytes(weight.decompressed_bytes)} "
             f"(tensor is {total / weight.decompressed_bytes:.2f}x)"),
        _row("saved as packed .pt", format_bytes(weight.serialized_bytes)),
    ]
    if weight.resident_bytes is not None:
        lines += [
            _row("REAL RAM after loading",
                 f"{format_bytes(weight.resident_bytes)} "
                 f"({weight.resident_bytes / total:.2f}x the tensor data)"),
            _row("peak RAM while loading", format_bytes(weight.peak_bytes)),
        ]
    if weight.overhead_bytes_per_record is not None:
        lines.append(
            _row("RAM overhead per record", format_bytes(weight.overhead_bytes_per_record))
        )
    lines.append("  Same bases in other representations (sequence only):")
    lines += [
        _row(f"  {name}", f"{format_bytes(size)} ({size / weight.sequence_bytes:.2f}x)")
        for name, size in compare_representations(weight.bases).items()
    ]
    return lines


def _context_section(analysis: Analysis) -> List[str]:
    context = analysis.context
    return [
        f"[3] Context window usage ({context.context_length} tokens, 1 token = 1 base)",
        _row("one record per window (padded)",
             f"{context.windows_per_record:,} windows, "
             f"{context.utilization_per_record:.1%} useful tokens"),
        _row("records concatenated (packed)",
             f"{context.windows_packed:,} windows, {context.utilization_packed:.1%} useful tokens"),
    ]


def _genomics_section(metrics: GenomicMetrics) -> List[str]:
    composition = "  ".join(
        f"{symbol}={count / metrics.bases:.2%}" for symbol, count in metrics.composition.items()
    )
    lines = [
        "[4] Genomic QC (computed on the tensors)",
        _row("format / records / bases",
             f"{metrics.file_format} / {metrics.records:,} / {metrics.bases:,}"),
        _row("length min / mean / max",
             f"{metrics.min_length:,} / {metrics.mean_length:,.1f} / {metrics.max_length:,}"),
        _row("N50 / L50", f"{metrics.n50:,} / {metrics.l50:,}"),
        _row("GC content", f"{metrics.gc_fraction:.2%}"),
        _row("composition (N=ambiguous)", composition),
    ]
    if metrics.quality is not None:
        quality = metrics.quality
        lines += [
            _row("mean Phred / error-based Phred",
                 f"{quality.mean_phred:.2f} / {quality.effective_phred:.2f}"),
            _row("bases >= Q20 / >= Q30",
                 f"{quality.q20_fraction:.2%} / {quality.q30_fraction:.2%}"),
        ]
    return lines


def _performance_section(analysis: Analysis) -> List[str]:
    speed = analysis.throughput
    return [
        f"[5] Performance (median of {speed.repeats})",
        _row("load time", f"{speed.median_seconds * 1000:,.2f} ms"),
        _row("throughput",
             f"{speed.megabases_per_second:,.1f} Mbp/s, {speed.records_per_second:,.0f} records/s"),
        _row("vs pure-Python parser", f"{speed.speedup_vs_python:.1f}x faster"),
    ]


def _checks_section(analysis: Analysis) -> List[str]:
    return ["[6] Validation checks"] + [
        f"  [{check.status}] {check.name:<20} {check.detail}" for check in analysis.checks
    ]


def render_text(analysis: Analysis, preview_bases: int) -> str:
    sections = [
        [f"=== {analysis.path} ==="],
        _preview_section(analysis, preview_bases),
        _weight_section(analysis),
        _context_section(analysis),
        _genomics_section(analysis.genomics),
        _performance_section(analysis),
        _checks_section(analysis),
    ]
    return "\n\n".join("\n".join(section) for section in sections)


def to_json_dict(analysis: Analysis) -> dict:
    weight = analysis.footprint
    return {
        "path": str(analysis.path),
        "footprint": {
            **asdict(weight),
            "tensor_bytes": weight.tensor_bytes,
            "overhead_bytes_per_record": weight.overhead_bytes_per_record,
            "alternatives": compare_representations(weight.bases),
        },
        "context": asdict(analysis.context),
        "genomics": asdict(analysis.genomics),
        "throughput": asdict(analysis.throughput),
        "checks": [asdict(check) for check in analysis.checks],
    }


# ========================================================================================
# Command line
# ========================================================================================

def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--path", help="FASTA/FASTQ file, or directory to search")
    parser.add_argument("--cuda", action="store_true", help="load the tensors on the GPU")
    parser.add_argument("--phred-offset", type=int, default=33, choices=(33, 64))
    parser.add_argument("--context-length", type=positive_int, default=1024,
                        help="model context window in tokens (default: 1024)")
    parser.add_argument("--repeats", type=positive_int, default=3,
                        help="benchmark repetitions (default: 3)")
    parser.add_argument("--preview", type=positive_int, default=20,
                        help="bases of the first record to print (default: 20)")
    parser.add_argument("--save-tensor", type=Path, metavar="FILE.pt",
                        help="keep the generated tensors (requires --path)")
    parser.add_argument("--json", type=Path, metavar="FILE.json",
                        help="also write the metrics as JSON")
    args = parser.parse_args()
    if args.save_tensor and not args.path:
        parser.error("--save-tensor requires --path")
    if args.cuda and not torch.cuda.is_available():
        parser.error("--cuda requested but no CUDA device is available")
    return args


def main() -> int:
    args = parse_args()
    settings = AnalysisSettings(
        to_cuda=args.cuda,
        phred_offset=args.phred_offset,
        context_length=args.context_length,
        repeats=args.repeats,
    )

    analyses = []
    with tempfile.TemporaryDirectory() as scratch:
        try:
            paths = (
                [find_genomic_file(args.path)] if args.path
                else write_synthetic_datasets(Path(scratch))
            )
            for path in paths:
                analysis = analyze_file(path, settings, args.save_tensor)
                print(render_text(analysis, args.preview), end="\n\n")
                analyses.append(analysis)
            if args.json:
                args.json.write_text(json.dumps([to_json_dict(a) for a in analyses], indent=2))
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2

    failed = sum(check.status == FAIL for a in analyses for check in a.checks)
    print(f"RESULT: {failed} failed check(s)" if failed else "RESULT: OK")
    return 1 if failed else 0


if __name__ == "__main__":
    if sys.argv[1:2] == [_RAM_PROBE_FLAG]:
        print(json.dumps(_measure_in_this_process(sys.argv[2], int(sys.argv[3]))))
        sys.exit(0)
    sys.exit(main())
