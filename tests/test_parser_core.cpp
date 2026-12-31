#include "fasta_parser_core.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <zlib.h>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

struct ScopedTempDir {
    fs::path path;

    ScopedTempDir() {
#if defined(__unix__) || defined(__APPLE__)
        std::string tmpl = (fs::temp_directory_path() / "ftl_core_test_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* created = ::mkdtemp(buf.data());
        if (created == nullptr) {
            throw std::runtime_error("mkdtemp failed to create isolated test directory");
        }
        path = fs::path(created);
#else
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("ftl_core_test_" + std::to_string(stamp));
        fs::create_directories(path);
#endif
    }

    ~ScopedTempDir() noexcept {
        std::error_code ec;
        if (!path.empty()) {
            fs::remove_all(path, ec);
        }
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

fs::path make_subdir(const fs::path& root, const char* name) {
    const fs::path sub = root / name;
    fs::create_directories(sub);
    return sub;
}

struct TestRecord {
    std::string id;
    std::string comment;
    int64_t length = 0;
    bool is_fastq = false;
    int64_t ambiguous_count = 0;
    int64_t invalid_count = 0;
    std::vector<int8_t> sequence;
    std::vector<uint8_t> quality;
    std::vector<uint8_t> soft_mask;
    bool has_quality = false;
    bool has_soft_mask = false;
};

std::vector<TestRecord> load_for_test(
    const std::string& path, const fasta_detail::ParserConfig& cfg = fasta_detail::ParserConfig{}) {
    std::vector<TestRecord> records;
    std::vector<int8_t> staged_seq;
    std::vector<uint8_t> staged_qual;
    std::unique_ptr<bool[]> staged_mask;
    int64_t staged_len = 0;
    bool staged_has_qual = false;
    bool staged_has_mask = false;

    auto alloc = [&](int64_t len, bool has_qual, bool has_mask) {
        fasta_detail::RecordBuffers bufs;
        staged_len = len;
        staged_seq.resize(static_cast<size_t>(len));
        bufs.sequence = staged_seq.data();

        staged_has_qual = has_qual;
        if (has_qual) {
            staged_qual.resize(static_cast<size_t>(len));
            bufs.quality = staged_qual.data();
        } else {
            staged_qual.clear();
        }

        staged_has_mask = has_mask;
        if (has_mask) {
            staged_mask = std::make_unique<bool[]>(static_cast<size_t>(len));
            bufs.soft_mask = staged_mask.get();
        } else {
            staged_mask.reset();
        }

        return bufs;
    };

    auto commit = [&](fasta_detail::ParsedRecordMeta&& meta, bool keep) {
        if (!keep) {
            staged_seq.clear();
            staged_qual.clear();
            staged_mask.reset();
            return;
        }
        TestRecord rec;
        rec.id = std::move(meta.id);
        rec.comment = std::move(meta.comment);
        rec.length = meta.length;
        rec.is_fastq = meta.is_fastq;
        rec.ambiguous_count = meta.ambiguous_count;
        rec.invalid_count = meta.invalid_count;
        rec.sequence = std::move(staged_seq);
        rec.quality = std::move(staged_qual);
        if (staged_has_mask && staged_mask) {
            rec.soft_mask.resize(static_cast<size_t>(staged_len));
            for (int64_t i = 0; i < staged_len; ++i) {
                rec.soft_mask[static_cast<size_t>(i)] =
                    staged_mask[static_cast<size_t>(i)] ? 1u : 0u;
            }
        }
        staged_mask.reset();
        rec.has_quality = staged_has_qual;
        rec.has_soft_mask = staged_has_mask;
        records.push_back(std::move(rec));
    };

    fasta_detail::parse_fasta_fastq_stream(path, cfg, alloc, commit);
    return records;
}

void write_bytes(const fs::path& p, const std::string& content) {
    std::ofstream out(p, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to create test file: " + p.string());
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void write_gzip(const fs::path& p, const std::string& content) {
    gzFile gz = gzopen(p.string().c_str(), "wb");
    if (!gz) {
        throw std::runtime_error("Failed to create gzip test file: " + p.string());
    }
    size_t offset = 0;
    while (offset < content.size()) {
        const unsigned int chunk =
            static_cast<unsigned int>(std::min<size_t>(content.size() - offset, 65536));
        const int written = gzwrite(gz, content.data() + offset, chunk);
        if (written <= 0) {
            gzclose(gz);
            throw std::runtime_error("gzwrite failed for: " + p.string());
        }
        offset += static_cast<size_t>(written);
    }
    if (gzclose(gz) != Z_OK) {
        throw std::runtime_error("gzclose failed for: " + p.string());
    }
}

std::string read_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

std::string make_pseudorandom_fasta(int num_records, int bases_per_record) {
    std::string payload;
    payload.reserve(static_cast<size_t>(num_records) * static_cast<size_t>(bases_per_record + 32));
    uint32_t rng = 0x12345678u;
    const char bases[4] = {'A', 'C', 'G', 'T'};
    for (int r = 0; r < num_records; ++r) {
        payload += ">contig_" + std::to_string(r) + "\n";
        for (int i = 0; i < bases_per_record; ++i) {
            rng = rng * 1664525u + 1013904223u;
            payload.push_back(bases[(rng >> 24) & 3u]);
        }
        payload.push_back('\n');
    }
    return payload;
}

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            throw std::runtime_error(                                                   \
                std::string("CHECK failed at line ") + std::to_string(__LINE__) +       \
                ": " + #cond);                                                          \
        }                                                                               \
    } while (0)

template <typename Fn>
std::string expect_throws(Fn&& fn, const std::string& expected_substr, const char* label) {
    try {
        fn();
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        if (msg.find(expected_substr) == std::string::npos) {
            throw std::runtime_error(
                std::string(label) + ": threw unexpected message '" + msg +
                "' (expected substring '" + expected_substr + "')");
        }
        return msg;
    }
    throw std::runtime_error(std::string(label) + ": expected exception was not thrown");
}

void test_plain_fasta_and_soft_mask(const fs::path& root) {
    const fs::path dir = make_subdir(root, "plain_fasta");
    const fs::path fa = dir / "sample.fa";
    write_bytes(fa, ">chr1 synthetic comment here\r\nACgt\r\nNRyW\r\n>chr2\nTGCA\n>empty_trailing\n");

    fasta_detail::ParserConfig cfg;
    cfg.track_soft_mask = true;
    const auto recs = load_for_test(fa.string(), cfg);

    CHECK(recs.size() == 2);
    CHECK(recs[0].id == "chr1");
    CHECK(recs[0].comment == "synthetic comment here");
    CHECK(recs[0].length == 8);
    CHECK(!recs[0].is_fastq);
    CHECK(!recs[0].has_quality);
    CHECK(recs[0].has_soft_mask);
    CHECK(recs[0].ambiguous_count == 4);
    CHECK(recs[0].invalid_count == 0);

    const std::vector<int8_t> expected_seq = {0, 1, 2, 3, 4, 4, 4, 4};
    const std::vector<uint8_t> expected_mask = {0, 0, 1, 1, 0, 0, 1, 0};
    CHECK(recs[0].sequence == expected_seq);
    CHECK(recs[0].soft_mask == expected_mask);

    CHECK(recs[1].id == "chr2");
    CHECK(recs[1].comment.empty());
    const std::vector<int8_t> expected_seq2 = {3, 2, 1, 0};
    CHECK(recs[1].sequence == expected_seq2);
}

void test_rna_mode_vs_dna_strict(const fs::path& root) {
    const fs::path dir = make_subdir(root, "rna_mode");
    const fs::path rna_fa = dir / "rna.fa";
    write_bytes(rna_fa, ">mrna1\nACGUacguN\n");

    {
        fasta_detail::ParserConfig cfg;
        cfg.track_soft_mask = true;
        CHECK(cfg.rna_mode == true);
        const auto recs = load_for_test(rna_fa.string(), cfg);
        CHECK(recs.size() == 1);
        const std::vector<int8_t> expected = {0, 1, 2, 3, 0, 1, 2, 3, 4};
        const std::vector<uint8_t> expected_mask = {0, 0, 0, 0, 1, 1, 1, 1, 0};
        CHECK(recs[0].sequence == expected);
        CHECK(recs[0].soft_mask == expected_mask);
        CHECK(recs[0].ambiguous_count == 1);
        CHECK(recs[0].invalid_count == 0);
    }

    {
        fasta_detail::ParserConfig cfg;
        cfg.rna_mode = false;
        const auto recs = load_for_test(rna_fa.string(), cfg);
        CHECK(recs.size() == 1);
        const std::vector<int8_t> expected = {0, 1, 2, 4, 0, 1, 2, 4, 4};
        CHECK(recs[0].sequence == expected);
        CHECK(recs[0].ambiguous_count == 3);
        CHECK(recs[0].invalid_count == 0);
    }
}

void test_fastq_quality_and_gzip(const fs::path& root) {
    const fs::path dir = make_subdir(root, "fastq_qual");
    const fs::path fq = dir / "reads.fq";
    const fs::path fq_gz = dir / "reads.fq.gz";
    // Include '@', '>', and '+' as leading Phred+33 quality characters to ensure
    // header pre-advance never confuses quality characters with record headers.
    const std::string fq_content =
        "@read1 lane=1\nACGTN\n+\n@>+!~\n"
        "@read2\ntgca\n+\n+@>I\n";
    write_bytes(fq, fq_content);
    write_gzip(fq_gz, fq_content);

    for (const auto& path : {fq, fq_gz}) {
        const auto recs = load_for_test(path.string());
        CHECK(recs.size() == 2);
        CHECK(recs[0].id == "read1");
        CHECK(recs[0].comment == "lane=1");
        CHECK(recs[0].is_fastq);
        CHECK(recs[0].has_quality);
        const std::vector<uint8_t> expected_q0 = {
            static_cast<uint8_t>('@' - 33),
            static_cast<uint8_t>('>' - 33),
            static_cast<uint8_t>('+' - 33),
            static_cast<uint8_t>('!' - 33),
            static_cast<uint8_t>('~' - 33),
        };
        CHECK(recs[0].quality == expected_q0);
        CHECK(recs[1].is_fastq);
        const std::vector<uint8_t> expected_q1 = {
            static_cast<uint8_t>('+' - 33),
            static_cast<uint8_t>('@' - 33),
            static_cast<uint8_t>('>' - 33),
            static_cast<uint8_t>('I' - 33),
        };
        CHECK(recs[1].quality == expected_q1);
    }

    {
        fasta_detail::ParserConfig cfg;
        cfg.parse_quality = false;
        const auto recs = load_for_test(fq.string(), cfg);
        CHECK(recs.size() == 2);
        CHECK(recs[0].is_fastq);
        CHECK(!recs[0].has_quality);
    }

    {
        const fs::path fq64 = dir / "reads64.fq";
        write_bytes(fq64, "@r64\nACGT\n+\n@ABh\n");
        fasta_detail::ParserConfig cfg;
        cfg.phred_offset = 64;
        const auto recs = load_for_test(fq64.string(), cfg);
        CHECK(recs.size() == 1);
        const std::vector<uint8_t> expected_q = {0, 1, 2, 40};
        CHECK(recs[0].quality == expected_q);
    }

    {
        fasta_detail::ParserConfig cfg;
        cfg.phred_offset = 64;
        expect_throws(
            [&]() { load_for_test(fq.string(), cfg); },
            "Invalid FASTQ quality byte",
            "phred33_with_offset64");
    }
}

void test_gzip_truncation_and_corruption(const fs::path& root) {
    const fs::path dir = make_subdir(root, "gzip_errors");
    const std::string payload = make_pseudorandom_fasta(5, 200'000);

    const fs::path ok_gz = dir / "ok.fa.gz";
    write_gzip(ok_gz, payload);
    const std::string gz_bytes = read_bytes(ok_gz);
    CHECK(gz_bytes.size() > 10000);

    {
        const auto recs = load_for_test(ok_gz.string());
        CHECK(recs.size() == 5);
        CHECK(recs[4].length == 200'000);
    }

    {
        const fs::path trunc_gz = dir / "trunc.fa.gz";
        write_bytes(trunc_gz, gz_bytes.substr(0, gz_bytes.size() / 2));
        expect_throws(
            [&]() { load_for_test(trunc_gz.string()); },
            "Truncated gzip stream",
            "truncated_gzip");
    }

    {
        std::string corrupt_bytes = gz_bytes;
        corrupt_bytes[corrupt_bytes.size() / 2] ^= static_cast<char>(0xFF);
        const fs::path corrupt_gz = dir / "corrupt.fa.gz";
        write_bytes(corrupt_gz, corrupt_bytes);
        expect_throws(
            [&]() { load_for_test(corrupt_gz.string()); },
            "decompression error",
            "corrupted_gzip");
    }
}

void test_fasta_plus_lines_and_mixed_format_attribution(const fs::path& root) {
    const fs::path dir = make_subdir(root, "format_integrity");

    // 1. FASTA record with '+' line followed by equal-length line (previously silently misparsed as FASTQ!)
    {
        const fs::path p = dir / "plus_eq_fasta.fa";
        write_bytes(p, ">c0\nACGT\n+notfastq\nGGGG\n");
        const std::string msg = expect_throws(
            [&]() { load_for_test(p.string()); },
            "Malformed FASTA record 'c0'",
            "fasta_plus_equal_len");
        CHECK(msg.find("unexpected '+' line") != std::string::npos);
    }

    // 2. FASTA record with '+' line followed by different-length line (kseq returns -2 on '>' header)
    {
        const fs::path p = dir / "plus_neq_fasta.fa";
        write_bytes(p, ">c0\nACGT\n+notfastq\nGG\n");
        const std::string msg = expect_throws(
            [&]() { load_for_test(p.string()); },
            "Malformed FASTA record 'c0'",
            "fasta_plus_unequal_len");
        CHECK(msg.find("unexpected '+' line") != std::string::npos);
    }

    // 3. FASTA record ending with '+' at EOF
    {
        const fs::path p = dir / "plus_eof_fasta.fa";
        write_bytes(p, ">c0\nACGT\n+");
        expect_throws(
            [&]() { load_for_test(p.string()); },
            "Malformed FASTA record 'c0'",
            "fasta_plus_eof");
    }

    // 4. Single-record FASTQ cut before '+'
    {
        const fs::path p = dir / "trunc_single.fq";
        write_bytes(p, "@r0\nACGTACGT");
        expect_throws(
            [&]() { load_for_test(p.string()); },
            "Truncated or malformed FASTQ",
            "single_fastq_cut_before_plus");
    }

    // 5. Multi-record FASTQ cut inside read 2 sequence line
    {
        const fs::path p = dir / "trunc_multi_seq.fq";
        write_bytes(p, "@r0\nACGT\n+\nIIII\n@r1\nACGT");
        const std::string msg = expect_throws(
            [&]() { load_for_test(p.string()); },
            "Truncated or malformed FASTQ",
            "multi_fastq_cut_mid_seq");
        CHECK(msg.find("'r1'") != std::string::npos);
    }

    // 6. Multi-record FASTQ cut right after header '@r1' (zero sequence bytes)
    {
        const fs::path p = dir / "trunc_multi_hdr.fq";
        write_bytes(p, "@r0\nACGT\n+\nIIII\n@r1");
        const std::string msg = expect_throws(
            [&]() { load_for_test(p.string()); },
            "Truncated or malformed FASTQ",
            "multi_fastq_cut_after_hdr");
        CHECK(msg.find("'r1'") != std::string::npos);
    }

    // 7. FASTQ cut inside quality line (qual shorter than seq -> kseq_read returns -2)
    {
        const fs::path p = dir / "trunc_qual.fq";
        write_bytes(p, "@r0\nACGT\n+\nIIII\n@r1\nACGT\n+\nII");
        const std::string msg = expect_throws(
            [&]() { load_for_test(p.string()); },
            "Truncated or mismatched FASTQ quality",
            "fastq_cut_mid_qual");
        CHECK(msg.find("'r1'") != std::string::npos);
    }

    // 8. Mixed FASTA followed by complete FASTQ: must blame 'r1', NEVER 'c0'!
    {
        const fs::path p = dir / "mixed_fa_fq.fa";
        write_bytes(p, ">c0\nACGT\n@r1\nTGCA\n+\nIIII\n");
        const std::string msg = expect_throws(
            [&]() { load_for_test(p.string()); },
            "Mixed FASTA/FASTQ format",
            "mixed_fasta_fastq");
        CHECK(msg.find("FASTQ record 'r1'") != std::string::npos);
        CHECK(msg.find("'c0'") == std::string::npos);
    }

    // 9. Mixed FASTA followed by truncated FASTQ: must still blame 'r1', NEVER 'c0'!
    {
        const fs::path p = dir / "mixed_fa_trunc_fq.fa";
        write_bytes(p, ">c0\nACGT\n@r1\nTGCA");
        const std::string msg = expect_throws(
            [&]() { load_for_test(p.string()); },
            "Mixed FASTA/FASTQ format",
            "mixed_fasta_trunc_fastq");
        CHECK(msg.find("FASTQ record 'r1'") != std::string::npos);
        CHECK(msg.find("'c0'") == std::string::npos);
    }

    // 10. Mixed FASTQ followed by FASTA: must blame 'c1'!
    {
        const fs::path p = dir / "mixed_fq_fa.fq";
        write_bytes(p, "@r0\nACGT\n+\nIIII\n>c1\nTGCA\n");
        const std::string msg = expect_throws(
            [&]() { load_for_test(p.string()); },
            "Mixed FASTA/FASTQ format",
            "mixed_fastq_fasta");
        CHECK(msg.find("FASTA record 'c1'") != std::string::npos);
        CHECK(msg.find("'r0'") == std::string::npos);
    }

    // 11. Dangling bare '>' or '@' at EOF
    {
        const fs::path p1 = dir / "dangling_gt.fa";
        write_bytes(p1, ">c0\nACGT\n>");
        expect_throws(
            [&]() { load_for_test(p1.string()); },
            "Truncated record header",
            "dangling_gt_eof");

        const fs::path p2 = dir / "dangling_at_in_fa.fa";
        write_bytes(p2, ">c0\nACGT\n@");
        expect_throws(
            [&]() { load_for_test(p2.string()); },
            "Mixed FASTA/FASTQ format",
            "dangling_at_in_fasta_eof");
    }
}

void test_invalid_iupac_and_skip_records(const fs::path& root) {
    const fs::path dir = make_subdir(root, "invalid_iupac");
    const fs::path p = dir / "invalid.fa";
    write_bytes(p, ">good1\nACGT\n>bad_protein\nACGTXZPQ\n>good2\nGGCC\n");

    expect_throws(
        [&]() { load_for_test(p.string()); },
        "Data integrity error",
        "strict_invalid_iupac");

    {
        fasta_detail::ParserConfig cfg;
        cfg.skip_invalid_records = true;
        const auto recs = load_for_test(p.string(), cfg);
        CHECK(recs.size() == 2);
        CHECK(recs[0].id == "good1");
        CHECK(recs[1].id == "good2");
    }

    {
        fasta_detail::ParserConfig cfg;
        cfg.max_invalid_fraction = 0.5;
        const auto recs = load_for_test(p.string(), cfg);
        CHECK(recs.size() == 3);
        CHECK(recs[1].invalid_count == 4);
    }
}

void test_config_and_file_errors(const fs::path& root) {
    const fs::path dir = make_subdir(root, "config_errors");
    const fs::path empty_fa = dir / "empty.fa";
    write_bytes(empty_fa, "");

    expect_throws(
        [&]() { load_for_test((dir / "does_not_exist.fa").string()); },
        "Unable to open file stream",
        "missing_file");

    expect_throws(
        [&]() { load_for_test(empty_fa.string()); },
        "No valid sequences found",
        "empty_file");

    {
        fasta_detail::ParserConfig cfg;
        cfg.max_invalid_fraction = -0.1;
        expect_throws(
            [&]() { load_for_test(empty_fa.string(), cfg); },
            "max_invalid_fraction",
            "negative_max_invalid");
    }
    {
        fasta_detail::ParserConfig cfg;
        cfg.max_invalid_fraction = std::numeric_limits<double>::quiet_NaN();
        expect_throws(
            [&]() { load_for_test(empty_fa.string(), cfg); },
            "max_invalid_fraction",
            "nan_max_invalid");
    }
    {
        fasta_detail::ParserConfig cfg;
        cfg.phred_offset = 127;
        expect_throws(
            [&]() { load_for_test(empty_fa.string(), cfg); },
            "phred_offset",
            "bad_phred_offset");
    }
}

void test_multithreaded_safety(const fs::path& root) {
    // Completely self-contained fixtures (no ordering dependency on earlier test suites).
    const fs::path dir = make_subdir(root, "mt_safety");
    const fs::path ok_gz = dir / "mt_ok.fa.gz";
    const fs::path trunc_gz = dir / "mt_trunc.fa.gz";
    const fs::path fq_gz = dir / "mt_reads.fq.gz";

    write_gzip(ok_gz, make_pseudorandom_fasta(4, 50'000));
    const std::string gz_bytes = read_bytes(ok_gz);
    write_bytes(trunc_gz, gz_bytes.substr(0, gz_bytes.size() / 2));
    write_gzip(fq_gz, "@r1\nACGTN\n+\n!I~#5\n@r2\ntgca\n+\nABCD\n");

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;

    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            try {
                for (int iter = 0; iter < 15; ++iter) {
                    if ((t + iter) % 3 == 0) {
                        const auto recs = load_for_test(ok_gz.string());
                        if (recs.size() != 4) {
                            failures.fetch_add(1);
                        }
                    } else if ((t + iter) % 3 == 1) {
                        const auto recs = load_for_test(fq_gz.string());
                        if (recs.size() != 2 || !recs[0].is_fastq) {
                            failures.fetch_add(1);
                        }
                    } else {
                        bool threw = false;
                        try {
                            load_for_test(trunc_gz.string());
                        } catch (const std::runtime_error&) {
                            threw = true;
                        }
                        if (!threw) {
                            failures.fetch_add(1);
                        }
                    }
                }
            } catch (...) {
                failures.fetch_add(1);
            }
        });
    }

    for (auto& th : threads) {
        th.join();
    }
    CHECK(failures.load() == 0);
}

} // namespace

int main() {
    try {
        ScopedTempDir tmp_dir;

        test_plain_fasta_and_soft_mask(tmp_dir.path);
        test_rna_mode_vs_dna_strict(tmp_dir.path);
        test_fastq_quality_and_gzip(tmp_dir.path);
        test_gzip_truncation_and_corruption(tmp_dir.path);
        test_fasta_plus_lines_and_mixed_format_attribution(tmp_dir.path);
        test_invalid_iupac_and_skip_records(tmp_dir.path);
        test_config_and_file_errors(tmp_dir.path);
        test_multithreaded_safety(tmp_dir.path);

        std::cout << "[PASS] All 8 C++ parser core unit test suites passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}
