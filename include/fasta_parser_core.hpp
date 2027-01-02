#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <zlib.h>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wparentheses"
#pragma GCC diagnostic ignored "-Wempty-body"
#endif

#include "third-party/kseq.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace fasta_detail {

constexpr int8_t ORD_AMBIGUOUS = 4;
constexpr int8_t ORD_INVALID = 5;

constexpr std::array<int8_t, 256> create_ascii_lut(bool rna_mode) {
    alignas(64) std::array<int8_t, 256> lut{};
    for (size_t i = 0; i < 256; ++i) {
        lut[i] = ORD_INVALID;
    }
    lut['A'] = lut['a'] = 0;
    lut['C'] = lut['c'] = 1;
    lut['G'] = lut['g'] = 2;
    lut['T'] = lut['t'] = 3;

    const int8_t uracil_code = rna_mode ? static_cast<int8_t>(3) : ORD_AMBIGUOUS;
    lut['U'] = lut['u'] = uracil_code;

    constexpr std::array<char, 22> ambiguous_codes = {
        'N', 'n', 'R', 'r', 'Y', 'y', 'S', 's', 'W', 'w', 'K', 'k',
        'M', 'm', 'B', 'b', 'D', 'd', 'H', 'h', 'V', 'v'
    };
    for (char c : ambiguous_codes) {
        lut[static_cast<unsigned char>(c)] = ORD_AMBIGUOUS;
    }
    return lut;
}

inline constexpr auto ASCII_TO_ORDINAL_RNA = create_ascii_lut(true);
inline constexpr auto ASCII_TO_ORDINAL_DNA_STRICT = create_ascii_lut(false);

struct CheckedGzStream {
    gzFile fp = nullptr;
    bool truncated = false;
    int last_error = Z_OK;
    std::string error_msg;
};

static int checked_gzread(CheckedGzStream* stream, void* buf, unsigned int len) {
    const int bytes = gzread(stream->fp, buf, len);
    int errnum = Z_OK;
    const char* msg = gzerror(stream->fp, &errnum);
    if (errnum == Z_BUF_ERROR) {
        stream->truncated = true;
        if (stream->error_msg.empty() && msg != nullptr && msg[0] != '\0') {
            stream->error_msg = msg;
        }
    } else if (errnum != Z_OK && errnum != Z_STREAM_END) {
        stream->last_error = errnum;
        if (stream->error_msg.empty() && msg != nullptr && msg[0] != '\0') {
            stream->error_msg = msg;
        }
    }
    if (bytes < 0 && stream->last_error == Z_OK) {
        stream->last_error = (errnum != Z_OK) ? errnum : Z_ERRNO;
        if (stream->error_msg.empty() && msg != nullptr && msg[0] != '\0') {
            stream->error_msg = msg;
        }
    }
    return bytes;
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wparentheses"
#pragma GCC diagnostic ignored "-Wempty-body"
#endif

KSEQ_INIT(CheckedGzStream*, checked_gzread)

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

struct GzFileDeleter {
    using pointer = gzFile;
    void operator()(gzFile fp) const noexcept {
        if (fp) {
            gzclose(fp);
        }
    }
};
using UniqueGzFile = std::unique_ptr<gzFile, GzFileDeleter>;

inline UniqueGzFile open_gz_file(const std::filesystem::path& filepath) {
#if defined(_WIN32)
    return UniqueGzFile(gzopen_w(filepath.c_str(), "rb"));
#else
    return UniqueGzFile(gzopen(filepath.c_str(), "rb"));
#endif
}

inline std::string path_to_utf8_display(const std::filesystem::path& filepath) {
#if defined(_WIN32)
    const auto u8 = filepath.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
#else
    return filepath.native();
#endif
}

struct KseqDeleter {
    void operator()(kseq_t* seq) const noexcept {
        if (seq) {
            kseq_destroy(seq);
        }
    }
};
using UniqueKseq = std::unique_ptr<kseq_t, KseqDeleter>;

struct ParserConfig {
    double max_invalid_fraction = 0.0;
    bool track_soft_mask = false;
    bool rna_mode = true;
    bool parse_quality = true;
    int phred_offset = 33;
    bool skip_invalid_records = false;
};

struct ParsedRecordMeta {
    std::string id;
    std::string comment;
    int64_t length = 0;
    bool is_fastq = false;
    int64_t ambiguous_count = 0;
    int64_t invalid_count = 0;
};

struct RecordBuffers {
    int8_t* sequence = nullptr;
    uint8_t* quality = nullptr;
    bool* soft_mask = nullptr;
};

inline void validate_parser_config(const ParserConfig& cfg) {
    if (std::isnan(cfg.max_invalid_fraction) ||
        cfg.max_invalid_fraction < 0.0 ||
        cfg.max_invalid_fraction > 1.0) {
        throw std::invalid_argument(
            "FastaLoadOptions.max_invalid_fraction must be within [0.0, 1.0].");
    }
    if (cfg.phred_offset < 0 || cfg.phred_offset > 126) {
        throw std::invalid_argument(
            "FastaLoadOptions.phred_offset must be within [0, 126] (typically 33 or 64).");
    }
}

// Streaming FASTA/FASTQ parser writing directly into caller-allocated destination buffers.
// `allocate_fn(seq_len, has_quality, has_soft_mask) -> RecordBuffers`
// `commit_fn(ParsedRecordMeta&&, bool keep)` receives `keep=false` for skipped invalid records.
template <typename AllocateFn, typename CommitFn>
size_t parse_fasta_fastq_stream(
    const std::filesystem::path& filepath,
    const ParserConfig& cfg,
    AllocateFn&& allocate_fn,
    CommitFn&& commit_fn) {
    validate_parser_config(cfg);

    const std::string display_path = path_to_utf8_display(filepath);

    UniqueGzFile fp = open_gz_file(filepath);
    if (!fp) {
        throw std::runtime_error("I/O Trap: Unable to open file stream at: " + display_path);
    }

    CheckedGzStream gz_stream;
    gz_stream.fp = fp.get();

    UniqueKseq seq(kseq_init(&gz_stream));
    if (!seq || !seq->f || !seq->f->buf) {
        throw std::bad_alloc();
    }

    auto check_stream_health = [&](bool check_eof_err) {
        if (gz_stream.last_error != Z_OK) {
            int final_err = Z_OK;
            const char* final_msg = gzerror(fp.get(), &final_err);
            const std::string detail = !gz_stream.error_msg.empty()
                                           ? gz_stream.error_msg
                                           : (final_msg != nullptr ? std::string(final_msg)
                                                                   : std::string("unknown zlib error"));
            throw std::runtime_error(
                "Stream read / decompression error in file '" + display_path + "': " + detail);
        }
        if (gz_stream.truncated) {
            const std::string detail = !gz_stream.error_msg.empty()
                                           ? gz_stream.error_msg
                                           : std::string("unexpected end of file");
            throw std::runtime_error(
                "Truncated gzip stream in file '" + display_path + "': " + detail);
        }
        if (check_eof_err) {
            int final_err = Z_OK;
            const char* final_msg = gzerror(fp.get(), &final_err);
            if (final_err != Z_OK && final_err != Z_STREAM_END) {
                throw std::runtime_error(
                    "Stream error at EOF in file '" + display_path + "': " +
                    (final_msg != nullptr ? std::string(final_msg) : std::string("unknown zlib error")));
            }
        }
    };

    const auto& lut = cfg.rna_mode ? ASCII_TO_ORDINAL_RNA : ASCII_TO_ORDINAL_DNA_STRICT;

    bool at_stream_start = true;
    bool has_format = false;
    bool expected_is_fastq = false;
    size_t accepted_records = 0;
    int64_t kseq_ret = 0;
    int active_header_char = 0;
    bool header_consumed_before_eof = false;

    while (true) {
        // Capture this record's opening '>' or '@' before kseq_read overwrites last_char
        // with the next record's lookahead header, while rejecting non-whitespace garbage.
        if (seq->last_char == 0) {
            int c = ks_getc(seq->f);
            if (at_stream_start && c == 0xEF) {
                const int b1 = ks_getc(seq->f);
                const int b2 = ks_getc(seq->f);
                check_stream_health(false);
                if (b1 != 0xBB || b2 != 0xBF) {
                    throw std::runtime_error(
                        "Malformed FASTA/FASTQ file '" + display_path +
                        "': unexpected non-header content before first '>' or '@' record.");
                }
                c = ks_getc(seq->f);
            }
            at_stream_start = false;

            while (c >= 0 && c != '>' && c != '@') {
                if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                    check_stream_health(false);
                    if (!has_format) {
                        throw std::runtime_error(
                            "Malformed FASTA/FASTQ file '" + display_path +
                            "': unexpected non-header content before first '>' or '@' record.");
                    }
                    throw std::runtime_error(
                        "Malformed FASTQ file '" + display_path +
                        "': unexpected trailing content after quality string.");
                }
                c = ks_getc(seq->f);
            }
            if (c < 0) {
                kseq_ret = c;
                active_header_char = 0;
                break;
            }
            seq->last_char = c;
        } else {
            at_stream_start = false;
        }

        active_header_char = seq->last_char;
        kseq_ret = kseq_read(seq.get());
        check_stream_health(false);
        if (kseq_ret < 0) {
            if (kseq_ret == -1) {
                header_consumed_before_eof = true;
            }
            break;
        }

        const bool header_is_fastq = (active_header_char == '@');
        const bool record_is_fastq = (seq->is_fastq != 0);
        const std::string_view record_id_view =
            (seq->name.s != nullptr) ? std::string_view(seq->name.s, seq->name.l)
                                     : std::string_view{};

        if (has_format && header_is_fastq != expected_is_fastq) {
            throw std::runtime_error(
                "Mixed FASTA/FASTQ format in '" + display_path + "': encountered " +
                (header_is_fastq ? "FASTQ" : "FASTA") + " record '" +
                std::string(record_id_view) + "' ('" +
                static_cast<char>(active_header_char) + "' header) in a " +
                (expected_is_fastq ? "FASTQ" : "FASTA") + " file.");
        }

        if (record_id_view.empty()) {
            throw std::runtime_error(
                std::string("Malformed ") + (header_is_fastq ? "FASTQ" : "FASTA") +
                " record header (empty record identifier) in '" + display_path + "'.");
        }

        if (!header_is_fastq && record_is_fastq) {
            throw std::runtime_error(
                "Malformed FASTA record '" + std::string(record_id_view) + "' in '" +
                display_path + "': encountered unexpected '+' line inside '>' FASTA record.");
        }
        if (header_is_fastq && !record_is_fastq) {
            throw std::runtime_error(
                "Truncated or malformed FASTQ record (missing '+' separator/quality string) in '" +
                display_path + "' at record '" + std::string(record_id_view) + "'.");
        }

        if (!has_format) {
            has_format = true;
            expected_is_fastq = header_is_fastq;
        }

        // kseq_read leaves the current FASTA record's '>' in last_char at EOF; clear it so
        // last_char != 0 strictly indicates a lookahead header for a following record.
        if (!record_is_fastq && (ks_eof(seq->f) || ks_err(seq->f))) {
            seq->last_char = 0;
        }

        const char* raw_seq_ptr = seq->seq.s;
        int64_t seq_len = static_cast<int64_t>(seq->seq.l);
        // kseq.h only strips trailing '\r' when str->l > 1, leaving a leading '\r'
        // when a FASTA record starts with an empty CRLF line.
        if (!record_is_fastq) {
            while (seq_len > 0 && raw_seq_ptr[0] == '\r') {
                ++raw_seq_ptr;
                --seq_len;
            }
        }
        if (seq_len == 0) {
            continue;
        }

        if (record_is_fastq && static_cast<int64_t>(seq->qual.l) != seq_len) {
            throw std::runtime_error(
                "Truncated or mismatched FASTQ quality string in '" + display_path +
                "' at record '" + std::string(record_id_view) + "'.");
        }

        const bool decode_quality = record_is_fastq && cfg.parse_quality;
        RecordBuffers bufs = allocate_fn(seq_len, decode_quality, cfg.track_soft_mask);
        if (bufs.sequence == nullptr ||
            (decode_quality && bufs.quality == nullptr) ||
            (cfg.track_soft_mask && bufs.soft_mask == nullptr)) {
            throw std::runtime_error("Allocation callback returned a null destination buffer.");
        }

        int8_t* raw_tensor_ptr = bufs.sequence;
        bool* raw_mask_ptr = cfg.track_soft_mask ? bufs.soft_mask : nullptr;

        int64_t ambiguous_count = 0;
        int64_t invalid_count = 0;

        if (raw_mask_ptr != nullptr) {
            for (int64_t i = 0; i < seq_len; ++i) {
                const unsigned char raw_c = static_cast<unsigned char>(raw_seq_ptr[i]);
                const int8_t code = lut[raw_c];
                raw_tensor_ptr[i] = code;
                ambiguous_count += (code == ORD_AMBIGUOUS);
                invalid_count += (code == ORD_INVALID);
                raw_mask_ptr[i] = (raw_c >= 'a' && raw_c <= 'z');
            }
        } else {
            for (int64_t i = 0; i < seq_len; ++i) {
                const unsigned char raw_c = static_cast<unsigned char>(raw_seq_ptr[i]);
                const int8_t code = lut[raw_c];
                raw_tensor_ptr[i] = code;
                ambiguous_count += (code == ORD_AMBIGUOUS);
                invalid_count += (code == ORD_INVALID);
            }
        }

        const double invalid_fraction =
            static_cast<double>(invalid_count) / static_cast<double>(seq_len);
        if (invalid_fraction > cfg.max_invalid_fraction) {
            if (cfg.skip_invalid_records) {
                ParsedRecordMeta skipped_meta;
                skipped_meta.id.assign(record_id_view.data(), record_id_view.size());
                commit_fn(std::move(skipped_meta), false);
                continue;
            }
            throw std::runtime_error(
                "Data integrity error in contig '" + std::string(record_id_view) +
                "': " + std::to_string(invalid_count) + "/" + std::to_string(seq_len) +
                " bytes (" + std::to_string(invalid_fraction * 100.0) +
                "%) are not valid IUPAC nucleotide codes. This usually signals a "
                "truncated or corrupted file rather than real biological ambiguity. "
                "Raise FastaLoadOptions.max_invalid_fraction or set skip_invalid_records=true.");
        }

        if (decode_quality) {
            const char* raw_qual_ptr = seq->qual.s;
            uint8_t* dst_qual_ptr = bufs.quality;
            const unsigned char offset = static_cast<unsigned char>(cfg.phred_offset);
            for (int64_t i = 0; i < seq_len; ++i) {
                const unsigned char raw_q = static_cast<unsigned char>(raw_qual_ptr[i]);
                if (raw_q < offset || raw_q > 126) {
                    throw std::runtime_error(
                        "Invalid FASTQ quality byte (ASCII " + std::to_string(raw_q) +
                        ") at position " + std::to_string(i) + " in record '" +
                        std::string(record_id_view) +
                        "' for phred_offset=" + std::to_string(cfg.phred_offset) + ".");
                }
                dst_qual_ptr[i] = static_cast<uint8_t>(raw_q - offset);
            }
        }

        ParsedRecordMeta meta;
        meta.id.assign(record_id_view.data(), record_id_view.size());
        if (seq->comment.l > 0 && seq->comment.s != nullptr) {
            std::string_view comment_view(seq->comment.s, seq->comment.l);
            while (!comment_view.empty() && comment_view.back() == '\r') {
                comment_view.remove_suffix(1);
            }
            meta.comment.assign(comment_view.data(), comment_view.size());
        }
        meta.length = seq_len;
        meta.is_fastq = record_is_fastq;
        meta.ambiguous_count = ambiguous_count;
        meta.invalid_count = invalid_count;

        commit_fn(std::move(meta), true);
        ++accepted_records;
    }

    check_stream_health(true);
    if (kseq_ret == -3) {
        throw std::runtime_error(
            "Stream read / decompression error in file '" + display_path + "'.");
    }

    if (kseq_ret == -2) {
        const std::string rec_id =
            (seq->name.s != nullptr) ? std::string(seq->name.s, seq->name.l) : std::string{};
        if (has_format && (active_header_char == '@') != expected_is_fastq) {
            throw std::runtime_error(
                "Mixed FASTA/FASTQ format in '" + display_path + "': encountered " +
                ((active_header_char == '@') ? "FASTQ" : "FASTA") + " record '" +
                rec_id + "' ('" + static_cast<char>(active_header_char) +
                "' header) in a " + (expected_is_fastq ? "FASTQ" : "FASTA") + " file.");
        }
        if (active_header_char == '>') {
            throw std::runtime_error(
                "Malformed FASTA record '" + rec_id + "' in '" + display_path +
                "': encountered unexpected '+' line inside '>' FASTA record.");
        }
        throw std::runtime_error(
            "Truncated or mismatched FASTQ quality string in '" + display_path +
            "' at record '" + rec_id + "'.");
    }

    if (header_consumed_before_eof) {
        if (has_format && (active_header_char == '@') != expected_is_fastq) {
            throw std::runtime_error(
                "Mixed FASTA/FASTQ format in '" + display_path + "': encountered dangling '" +
                std::string(1, static_cast<char>(active_header_char)) +
                "' header at EOF in a " + (expected_is_fastq ? "FASTQ" : "FASTA") + " file.");
        }
        throw std::runtime_error(
            "Truncated record header ('" +
            std::string(1, static_cast<char>(active_header_char)) +
            "' at end of file) in '" + display_path + "'.");
    }

    if (kseq_ret < -1) {
        throw std::runtime_error(
            "Unexpected parser failure (" + std::to_string(kseq_ret) + ") in '" + display_path +
            "'.");
    }

    if (accepted_records == 0) {
        throw std::runtime_error("No valid sequences found in file: " + display_path);
    }

    return accepted_records;
}

} // namespace fasta_detail
