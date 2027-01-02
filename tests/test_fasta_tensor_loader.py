import gzip
import random
import threading
from pathlib import Path

import pytest
import torch

ftl = pytest.importorskip(
    "fasta_tensor_loader",
    reason="Compiled C++ extension 'fasta_tensor_loader' is not installed in this environment",
)


@pytest.fixture
def sample_fasta(tmp_path: Path) -> Path:
    path = tmp_path / "sample.fa"
    path.write_bytes(b">chr1 synthetic contig\r\nACgt\r\nNRyW\r\n>chr2\nTGCA\n")
    return path


@pytest.fixture
def sample_fasta_gz(tmp_path: Path) -> Path:
    rng = random.Random(42)
    records = []
    for i in range(4):
        seq = "".join(rng.choice("ACGT") for _ in range(50_000))
        records.append(f">contig_{i} len=50000\n{seq}\n")
    payload = "".join(records).encode("ascii")
    path = tmp_path / "sample.fa.gz"
    path.write_bytes(gzip.compress(payload))
    return path


@pytest.fixture
def sample_fastq_gz(tmp_path: Path) -> Path:
    payload = (
        "@read1 lane=1\nACGTN\n+\n@>+!~\n"
        "@read2\ntgca\n+\n+@>I\n"
    ).encode("ascii")
    path = tmp_path / "reads.fq.gz"
    path.write_bytes(gzip.compress(payload))
    return path


def test_default_options_and_docstrings():
    opts = ftl.FastaLoadOptions()
    assert opts.to_cuda is False
    assert opts.pinned_memory is False
    assert opts.non_blocking_dma is True
    assert opts.device_index == 0
    assert opts.max_invalid_fraction == 0.0
    assert opts.track_soft_mask is False
    assert opts.rna_mode is True
    assert opts.parse_quality is True
    assert opts.phred_offset == 33
    assert opts.skip_invalid_records is False
    assert opts.on_cuda_error == "fallback"

    kw_opts = ftl.FastaLoadOptions(track_soft_mask=True, rna_mode=False, phred_offset=64)
    assert kw_opts.track_soft_mask is True
    assert kw_opts.rna_mode is False
    assert kw_opts.phred_offset == 64
    assert "FastaLoadOptions(" in repr(kw_opts)

    assert "parse_quality" in (ftl.__doc__ or "")
    assert "17%" in (ftl.FastaLoadOptions.__doc__ or "")


def test_load_plain_fasta_and_soft_mask(sample_fasta: Path):
    opts = ftl.FastaLoadOptions(track_soft_mask=True)
    results = ftl.load_fasta_tensors(sample_fasta, opts)

    assert len(results) == 2

    rec0 = results[0]
    assert rec0.id == "chr1"
    assert rec0.comment == "synthetic contig"
    assert rec0.length == len(rec0) == 8
    assert rec0.is_fastq is False
    assert rec0.ambiguous_count == 4
    assert rec0.invalid_count == 0
    assert rec0.sequence.dtype == torch.int8
    assert rec0.sequence.device.type == "cpu"
    assert rec0.sequence.is_contiguous()
    assert not rec0.sequence.is_pinned()
    assert rec0.sequence.tolist() == [0, 1, 2, 3, 4, 4, 4, 4]
    assert rec0.soft_mask.dtype == torch.bool
    assert rec0.soft_mask.tolist() == [False, False, True, True, False, False, True, False]
    assert rec0.quality is None
    assert "GenomicSequence(" in repr(rec0)

    rec1 = results[1]
    assert rec1.id == "chr2"
    assert rec1.comment == ""
    assert rec1.sequence.tolist() == [3, 2, 1, 0]


def test_rna_uracil_mapping_modes(tmp_path: Path):
    rna_fa = tmp_path / "rna.fa"
    rna_fa.write_text(">mrna\nACGUacguN\n", encoding="ascii")

    rec_rna = ftl.load_fasta_tensors(str(rna_fa), ftl.FastaLoadOptions(track_soft_mask=True))[0]
    assert rec_rna.sequence.tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 4]
    assert rec_rna.soft_mask.tolist() == [False, False, False, False, True, True, True, True, False]
    assert rec_rna.ambiguous_count == 1
    assert rec_rna.invalid_count == 0

    rec_dna = ftl.load_fasta_tensors(str(rna_fa), ftl.FastaLoadOptions(rna_mode=False))[0]
    assert rec_dna.sequence.tolist() == [0, 1, 2, 4, 0, 1, 2, 4, 4]
    assert rec_dna.ambiguous_count == 3


def test_fastq_phred33_and_phred64(sample_fastq_gz: Path, tmp_path: Path):
    results = ftl.load_fasta_tensors(sample_fastq_gz)
    assert len(results) == 2

    r0, r1 = results
    assert r0.id == "read1"
    assert r0.comment == "lane=1"
    assert r0.is_fastq is True
    assert r0.sequence.dtype == torch.int8
    assert r0.sequence.tolist() == [0, 1, 2, 3, 4]
    assert r0.quality.dtype == torch.uint8
    assert r0.quality.is_contiguous()
    assert r0.quality.tolist() == [ord(c) - 33 for c in "@>+!~"]

    assert r1.is_fastq is True
    assert r1.quality.tolist() == [ord(c) - 33 for c in "+@>I"]

    no_qual = ftl.load_fasta_tensors(sample_fastq_gz, ftl.FastaLoadOptions(parse_quality=False))
    assert no_qual[0].is_fastq is True
    assert no_qual[0].quality is None

    fq64 = tmp_path / "reads64.fq"
    fq64.write_text("@r64\nACGT\n+\n@ABh\n", encoding="ascii")
    rec64 = ftl.load_fasta_tensors(fq64, ftl.FastaLoadOptions(phred_offset=64))[0]
    assert rec64.quality.dtype == torch.uint8
    assert rec64.quality.tolist() == [0, 1, 2, 40]

    with pytest.raises(RuntimeError, match="Invalid FASTQ quality byte"):
        ftl.load_fasta_tensors(sample_fastq_gz, ftl.FastaLoadOptions(phred_offset=64))


def test_truncated_and_corrupted_gzip_raise(sample_fasta_gz: Path, tmp_path: Path):
    raw_gz = sample_fasta_gz.read_bytes()

    trunc_gz = tmp_path / "trunc.fa.gz"
    trunc_gz.write_bytes(raw_gz[: len(raw_gz) // 2])
    with pytest.raises(RuntimeError, match="Truncated gzip stream"):
        ftl.load_fasta_tensors(trunc_gz)

    corrupt_bytes = bytearray(raw_gz)
    corrupt_bytes[len(corrupt_bytes) // 2] ^= 0xFF
    corrupt_gz = tmp_path / "corrupt.fa.gz"
    corrupt_gz.write_bytes(bytes(corrupt_bytes))
    with pytest.raises(RuntimeError, match="decompression error"):
        ftl.load_fasta_tensors(corrupt_gz)


def test_fasta_plus_lines_and_mixed_format_attribution(tmp_path: Path):
    plus_eq = tmp_path / "plus_eq.fa"
    plus_eq.write_text(">c0\nACGT\n+notfastq\nGGGG\n", encoding="ascii")
    with pytest.raises(RuntimeError, match=r"Malformed FASTA record 'c0'.*unexpected '\+' line"):
        ftl.load_fasta_tensors(plus_eq)

    plus_neq = tmp_path / "plus_neq.fa"
    plus_neq.write_text(">c0\nACGT\n+notfastq\nGG\n", encoding="ascii")
    with pytest.raises(RuntimeError, match=r"Malformed FASTA record 'c0'.*unexpected '\+' line"):
        ftl.load_fasta_tensors(plus_neq)

    fa_then_fq = tmp_path / "fa_then_fq.fa"
    fa_then_fq.write_text(">c0\nACGT\n@r1\nTGCA\n+\nIIII\n", encoding="ascii")
    with pytest.raises(RuntimeError) as exc_info:
        ftl.load_fasta_tensors(fa_then_fq)
    msg = str(exc_info.value)
    assert "Mixed FASTA/FASTQ format" in msg
    assert "FASTQ record 'r1'" in msg
    assert "'c0'" not in msg

    fq_then_fa = tmp_path / "fq_then_fa.fq"
    fq_then_fa.write_text("@r0\nACGT\n+\nIIII\n>c1\nTGCA\n", encoding="ascii")
    with pytest.raises(RuntimeError) as exc_info2:
        ftl.load_fasta_tensors(fq_then_fa)
    msg2 = str(exc_info2.value)
    assert "Mixed FASTA/FASTQ format" in msg2
    assert "FASTA record 'c1'" in msg2
    assert "'r0'" not in msg2

    trunc_seq = tmp_path / "trunc_seq.fq"
    trunc_seq.write_text("@r0\nACGT\n+\nIIII\n@r1\nACGT", encoding="ascii")
    with pytest.raises(RuntimeError, match="Truncated or malformed FASTQ.*'r1'"):
        ftl.load_fasta_tensors(trunc_seq)

    trunc_qual = tmp_path / "trunc_qual.fq"
    trunc_qual.write_text("@r0\nACGT\n+\nIIII\n@r1\nACGT\n+\nII", encoding="ascii")
    with pytest.raises(RuntimeError, match="Truncated or mismatched FASTQ quality.*'r1'"):
        ftl.load_fasta_tensors(trunc_qual)

    dangling = tmp_path / "dangling.fa"
    dangling.write_text(">c0\nACGT\n>", encoding="ascii")
    with pytest.raises(RuntimeError, match="Truncated record header"):
        ftl.load_fasta_tensors(dangling)


def test_crlf_strict_framing_and_device_validation(sample_fasta: Path, tmp_path: Path):
    with pytest.raises(IndexError, match="device_index"):
        ftl.load_fasta_tensors(sample_fasta, ftl.FastaLoadOptions(device_index=-1))

    crlf_fa = tmp_path / "crlf.fa"
    crlf_fa.write_bytes(b"\xef\xbb\xbf>chr1 \r\n\r\nACGT\r\n")
    rec = ftl.load_fasta_tensors(crlf_fa)[0]
    assert rec.id == "chr1"
    assert rec.comment == ""
    assert rec.sequence.tolist() == [0, 1, 2, 3]

    html_fa = tmp_path / "404.fa"
    html_fa.write_bytes(b"<html>\nACGT\n")
    with pytest.raises(RuntimeError, match="unexpected non-header content"):
        ftl.load_fasta_tensors(html_fa)

    extra_qual = tmp_path / "extra_qual.fq"
    extra_qual.write_bytes(b"@r1\nACGT\n+\nIIII\nGGGG\n@r2\nTGCA\n+\nIIII\n")
    with pytest.raises(RuntimeError, match="unexpected trailing content after quality string"):
        ftl.load_fasta_tensors(extra_qual)

    dangling_nl = tmp_path / "dangling_nl.fa"
    dangling_nl.write_bytes(b">c0\nACGT\n>\n")
    with pytest.raises(RuntimeError, match="empty record identifier"):
        ftl.load_fasta_tensors(dangling_nl)


def test_invalid_iupac_and_skip_invalid_records(tmp_path: Path):
    fa = tmp_path / "invalid.fa"
    fa.write_text(">good1\nACGT\n>bad\nACGTXZPQ\n>good2\nGGCC\n", encoding="ascii")

    with pytest.raises(RuntimeError, match="Data integrity error"):
        ftl.load_fasta_tensors(fa)

    kept = ftl.load_fasta_tensors(fa, ftl.FastaLoadOptions(skip_invalid_records=True))
    assert [r.id for r in kept] == ["good1", "good2"]

    permissive = ftl.load_fasta_tensors(fa, ftl.FastaLoadOptions(max_invalid_fraction=0.5))
    assert len(permissive) == 3
    assert permissive[1].invalid_count == 4


def test_multithreaded_gil_release(sample_fasta_gz: Path, sample_fastq_gz: Path):
    errors = []

    def worker(idx: int):
        try:
            target = sample_fasta_gz if idx % 2 == 0 else sample_fastq_gz
            expected = 4 if idx % 2 == 0 else 2
            res = ftl.load_fasta_tensors(target)
            assert len(res) == expected
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []


def test_on_cuda_error_option_values():
    opts = ftl.FastaLoadOptions(on_cuda_error="raise")
    assert opts.on_cuda_error == "raise"
    assert "on_cuda_error='raise'" in repr(opts)
    opts.on_cuda_error = "fallback"
    assert opts.on_cuda_error == "fallback"

    with pytest.raises(ValueError, match="on_cuda_error"):
        ftl.FastaLoadOptions(on_cuda_error="ignore")
    with pytest.raises(ValueError, match="on_cuda_error"):
        opts.on_cuda_error = "ignore"


def test_eager_options_validation_and_unicode_paths(tmp_path: Path):
    with pytest.raises(IndexError, match="device_index"):
        ftl.FastaLoadOptions(device_index=-1)
    for bad_frac in (-0.1, 1.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="max_invalid_fraction"):
            ftl.FastaLoadOptions(max_invalid_fraction=bad_frac)
    for bad_phred in (-1, 127):
        with pytest.raises(ValueError, match="phred_offset"):
            ftl.FastaLoadOptions(phred_offset=bad_phred)

    opts = ftl.FastaLoadOptions()
    with pytest.raises(IndexError, match="device_index"):
        opts.device_index = -5
    assert opts.device_index == 0

    for bad_frac in (-0.01, 2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_invalid_fraction"):
            opts.max_invalid_fraction = bad_frac
    assert opts.max_invalid_fraction == 0.0

    for bad_phred in (-1, 200):
        with pytest.raises(ValueError, match="phred_offset"):
            opts.phred_offset = bad_phred
    assert opts.phred_offset == 33

    unicode_fq = tmp_path / "échantillon_αβγ_配列.fq.gz"
    unicode_fq.write_bytes(gzip.compress(b"@read_u\nACGT\n+\nIIII\n"))
    for target in (unicode_fq, str(unicode_fq)):
        recs = ftl.load_fasta_tensors(target)
        assert len(recs) == 1
        assert recs[0].id == "read_u"
        assert recs[0].sequence.tolist() == [0, 1, 2, 3]

    unicode_bad = tmp_path / "cassé_αβγ.fa"
    unicode_bad.write_bytes(b"")
    with pytest.raises(RuntimeError, match="cassé_αβγ\\.fa"):
        ftl.load_fasta_tensors(unicode_bad)


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without a CUDA GPU")
@pytest.mark.parametrize("pinned", [False, True])
def test_missing_gpu_falls_back_to_cpu(sample_fastq_gz: Path, capfd, pinned: bool):
    expected = ftl.load_fasta_tensors(sample_fastq_gz)
    capfd.readouterr()
    got = ftl.load_fasta_tensors(
        sample_fastq_gz, ftl.FastaLoadOptions(to_cuda=True, pinned_memory=pinned)
    )
    assert "Falling back to CPU" in capfd.readouterr().err
    assert [r.id for r in got] == [r.id for r in expected]
    for a, b in zip(got, expected):
        assert a.sequence.device.type == "cpu"
        assert torch.equal(a.sequence, b.sequence)
        assert torch.equal(a.quality, b.quality)


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without a CUDA GPU")
def test_missing_gpu_raises_when_requested(sample_fastq_gz: Path):
    opts = ftl.FastaLoadOptions(to_cuda=True, on_cuda_error="raise")
    with pytest.raises(RuntimeError, match="CUDA"):
        ftl.load_fasta_tensors(sample_fastq_gz, opts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_out_of_memory_falls_back_to_cpu(sample_fasta_gz: Path):
    expected = ftl.load_fasta_tensors(sample_fasta_gz)
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.0)  # every new GPU allocation fails
    try:
        got = ftl.load_fasta_tensors(sample_fasta_gz, ftl.FastaLoadOptions(to_cuda=True))
        with pytest.raises(RuntimeError):
            ftl.load_fasta_tensors(
                sample_fasta_gz, ftl.FastaLoadOptions(to_cuda=True, on_cuda_error="raise")
            )
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    assert len(got) == len(expected)
    for a, b in zip(got, expected):
        assert a.sequence.device.type == "cpu"
        assert torch.equal(a.sequence, b.sequence)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_and_pinned_memory_transfer(sample_fastq_gz: Path):
    try:
        opts = ftl.FastaLoadOptions(to_cuda=True, pinned_memory=True, non_blocking_dma=True)
        results = ftl.load_fasta_tensors(sample_fastq_gz, opts)
        torch.cuda.synchronize(opts.device_index)
        assert len(results) == 2
        for rec in results:
            assert rec.sequence.is_cuda
            assert rec.quality.is_cuda

        cpu_pinned = ftl.load_fasta_tensors(
            sample_fastq_gz, ftl.FastaLoadOptions(to_cuda=False, pinned_memory=True)
        )
        assert not cpu_pinned[0].sequence.is_cuda
        assert cpu_pinned[0].sequence.is_pinned()
    finally:
        torch.cuda.empty_cache()
