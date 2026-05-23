#include "fuxi_nova/dtype.h"
#include "fuxi_nova/static_config.h"
#include "fuxi_nova/thread_team.h"

#ifndef FUXI_NOVA_ENABLE_SVE
#define FUXI_NOVA_ENABLE_SVE 0
#endif

#if FUXI_NOVA_ENABLE_SVE
#include <arm_sve.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using fuxi_nova::StaticConfig;

constexpr int kTile = StaticConfig::kAttnTile;
constexpr int kTileCount = StaticConfig::kWindowTokensPadded / StaticConfig::kAttnTile;
constexpr int kTileElements = kTile * kTile;
constexpr int kValidTokens = StaticConfig::kWindowTokens;
constexpr int kPaddedTokens = StaticConfig::kWindowTokensPadded;
constexpr int kHeads = StaticConfig::kHeads;
constexpr int kHeadDim = StaticConfig::kHeadDim;
constexpr int kWindows = StaticConfig::kWindows;
constexpr int kSlicesPerBlock = kWindows * kHeads;
constexpr float kAttentionScale = 1.0f / 8.0f;
volatile double g_sink = 0.0;

enum class ExpImpl {
    ProdDouble,
    FloatExpf,
    PolyExp5,
    PolyExp7,
    SvePolyExp5,
    SvePolyExp7,
    SveFexpaExp2,
    FastExpBits,
};

enum class CaseKind {
    NoMask,
    Masked,
    OddMix,
};

enum class ModeKind {
    Full,
    NoZero,
    NoWrite,
    NoAccScale,
    MathOnly,
};

enum class DistributionKind {
    Normal,
    Wide,
    Peaky,
};

struct BenchConfig {
    int threads = 36;
    int repeat = 5;
    int warmup = 1;
    int slices = kSlicesPerBlock;
    DistributionKind distribution = DistributionKind::Normal;
    std::vector<CaseKind> cases{CaseKind::NoMask, CaseKind::OddMix, CaseKind::Masked};
    std::vector<ExpImpl> impls{
        ExpImpl::ProdDouble,
        ExpImpl::FloatExpf,
        ExpImpl::PolyExp5,
        ExpImpl::PolyExp7,
        ExpImpl::FastExpBits};
    std::vector<ModeKind> modes{ModeKind::Full, ModeKind::NoZero, ModeKind::NoWrite, ModeKind::NoAccScale, ModeKind::MathOnly};
    bool check = true;
};

struct ThreadScratch {
    std::vector<std::uint16_t> p_packed;
    std::vector<float> row_max;
    std::vector<float> row_sum;
    std::vector<float> o_acc;
    std::vector<float> score_values;
    std::vector<float> exp_values;

    ThreadScratch()
        : p_packed(static_cast<std::size_t>(kTileElements), fuxi_nova::f32_to_bf16(0.0f)),
          row_max(static_cast<std::size_t>(kTile), 0.0f),
          row_sum(static_cast<std::size_t>(kTile), 0.0f),
          o_acc(static_cast<std::size_t>(kTile) * kHeadDim, 0.0f),
          score_values(static_cast<std::size_t>(kTile), 0.0f),
          exp_values(static_cast<std::size_t>(kTile), 0.0f) {}
};

struct WorkCount {
    std::uint64_t active_elements = 0;
    std::uint64_t active_row_tiles = 0;
    std::uint64_t p_zero_elements = 0;
};

struct BenchOnceResult {
    double wall_ms = 0.0;
    double thread_avg_ms = 0.0;
    double thread_min_ms = 0.0;
    double thread_max_ms = 0.0;
    double checksum = 0.0;
};

struct BenchResult {
    double wall_ms = 0.0;
    double thread_avg_ms = 0.0;
    double thread_min_ms = 0.0;
    double thread_max_ms = 0.0;
    double checksum = 0.0;
};

struct CheckStats {
    std::size_t count = 0;
    std::size_t nonfinite = 0;
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rmse = 0.0;
    double max_rel = 0.0;
    double row_sum_max_abs = 0.0;
};

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::vector<std::string> split_csv(const std::string& text) {
    std::vector<std::string> out;
    std::size_t begin = 0;
    while (begin <= text.size()) {
        std::size_t end = text.find(',', begin);
        if (end == std::string::npos) {
            end = text.size();
        }
        std::string item = text.substr(begin, end - begin);
        item.erase(item.begin(), std::find_if(item.begin(), item.end(), [](unsigned char c) {
            return !std::isspace(c);
        }));
        item.erase(std::find_if(item.rbegin(), item.rend(), [](unsigned char c) {
            return !std::isspace(c);
        }).base(), item.end());
        if (!item.empty()) {
            out.push_back(item);
        }
        if (end == text.size()) {
            break;
        }
        begin = end + 1;
    }
    return out;
}

const char* exp_impl_name(ExpImpl impl) {
    switch (impl) {
        case ExpImpl::ProdDouble:
            return "prod_double";
        case ExpImpl::FloatExpf:
            return "float_expf";
        case ExpImpl::PolyExp5:
            return "poly_exp5";
        case ExpImpl::PolyExp7:
            return "poly_exp7";
        case ExpImpl::SvePolyExp5:
            return "sve_poly_exp5";
        case ExpImpl::SvePolyExp7:
            return "sve_poly_exp7";
        case ExpImpl::SveFexpaExp2:
            return "sve_fexpa_exp2";
        case ExpImpl::FastExpBits:
            return "fast_exp_bits";
    }
    return "unknown";
}

const char* case_name(CaseKind kind) {
    switch (kind) {
        case CaseKind::NoMask:
            return "nomask";
        case CaseKind::Masked:
            return "masked";
        case CaseKind::OddMix:
            return "odd_mix";
    }
    return "unknown";
}

const char* mode_name(ModeKind kind) {
    switch (kind) {
        case ModeKind::Full:
            return "full";
        case ModeKind::NoZero:
            return "no_zero";
        case ModeKind::NoWrite:
            return "no_write";
        case ModeKind::NoAccScale:
            return "no_acc_scale";
        case ModeKind::MathOnly:
            return "math_only";
    }
    return "unknown";
}

const char* distribution_name(DistributionKind kind) {
    switch (kind) {
        case DistributionKind::Normal:
            return "normal";
        case DistributionKind::Wide:
            return "wide";
        case DistributionKind::Peaky:
            return "peaky";
    }
    return "unknown";
}

ExpImpl parse_exp_impl(const std::string& text) {
    if (text == "prod_double") {
        return ExpImpl::ProdDouble;
    }
    if (text == "float_expf") {
        return ExpImpl::FloatExpf;
    }
    if (text == "poly_exp5" || text == "poly5") {
        return ExpImpl::PolyExp5;
    }
    if (text == "poly_exp7" || text == "poly7") {
        return ExpImpl::PolyExp7;
    }
    if (text == "sve_poly_exp5" || text == "sve_poly5" || text == "sve5") {
        return ExpImpl::SvePolyExp5;
    }
    if (text == "sve_poly_exp7" || text == "sve_poly7" || text == "sve7") {
        return ExpImpl::SvePolyExp7;
    }
    if (text == "sve_fexpa_exp2" || text == "sve_fexpa" || text == "fexpa") {
        return ExpImpl::SveFexpaExp2;
    }
    if (text == "fast_exp_bits" || text == "fast") {
        return ExpImpl::FastExpBits;
    }
    throw std::invalid_argument("unknown impl: " + text);
}

CaseKind parse_case_kind(const std::string& text) {
    if (text == "nomask") {
        return CaseKind::NoMask;
    }
    if (text == "masked") {
        return CaseKind::Masked;
    }
    if (text == "odd_mix" || text == "odd") {
        return CaseKind::OddMix;
    }
    throw std::invalid_argument("unknown case: " + text);
}

ModeKind parse_mode_kind(const std::string& text) {
    if (text == "full") {
        return ModeKind::Full;
    }
    if (text == "no_zero") {
        return ModeKind::NoZero;
    }
    if (text == "no_write") {
        return ModeKind::NoWrite;
    }
    if (text == "no_acc_scale") {
        return ModeKind::NoAccScale;
    }
    if (text == "math_only") {
        return ModeKind::MathOnly;
    }
    throw std::invalid_argument("unknown mode: " + text);
}

DistributionKind parse_distribution(const std::string& text) {
    if (text == "normal") {
        return DistributionKind::Normal;
    }
    if (text == "wide") {
        return DistributionKind::Wide;
    }
    if (text == "peaky") {
        return DistributionKind::Peaky;
    }
    throw std::invalid_argument("unknown distribution: " + text);
}

bool parse_bool_arg(const std::string& text) {
    return !(text == "0" || text == "false" || text == "FALSE" ||
             text == "off" || text == "OFF" || text == "no" || text == "NO");
}

std::string join_names(const std::vector<CaseKind>& values) {
    std::ostringstream out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out << ",";
        }
        out << case_name(values[i]);
    }
    return out.str();
}

std::string join_names(const std::vector<ExpImpl>& values) {
    std::ostringstream out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out << ",";
        }
        out << exp_impl_name(values[i]);
    }
    return out.str();
}

std::string join_names(const std::vector<ModeKind>& values) {
    std::ostringstream out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out << ",";
        }
        out << mode_name(values[i]);
    }
    return out.str();
}

void print_usage() {
    std::cout << R"(Usage:
  attention_softmax_bench [options]

Options:
  --threads N       default 36
  --repeat N        default 5
  --warmup N        default 1
  --slices N        default 3072, one production block worth of window-head slices
  --cases LIST      default nomask,odd_mix,masked
  --impls LIST      default prod_double,float_expf,poly_exp5,poly_exp7,fast_exp_bits
                    optional with SVE build: sve_poly_exp5,sve_poly_exp7,sve_fexpa_exp2
  --modes LIST      default full,no_zero,no_write,no_acc_scale,math_only
  --dist NAME       default normal; one of normal,wide,peaky
  --check 0|1       default 1
  --help

Case meanings:
  nomask    all slices use valid-token mask only
  masked    all slices use shifted latitude split mask
  odd_mix   production odd block mix: only last latitude row windows are masked

Mode meanings:
  full          production-like: zero P tile, online exp, write packed P, scale O accumulator
  no_zero       skip P tile zero fill
  no_write      skip packed P writes
  no_acc_scale  skip O accumulator alpha scaling
  math_only     skip zero fill, packed P writes, and O accumulator scaling
)";
}

BenchConfig parse_args(int argc, char** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("missing value for ") + name);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage();
            std::exit(0);
        } else if (arg == "--threads") {
            cfg.threads = std::atoi(require_value("--threads").c_str());
        } else if (arg == "--repeat") {
            cfg.repeat = std::atoi(require_value("--repeat").c_str());
        } else if (arg == "--warmup") {
            cfg.warmup = std::atoi(require_value("--warmup").c_str());
        } else if (arg == "--slices") {
            cfg.slices = std::atoi(require_value("--slices").c_str());
        } else if (arg == "--cases") {
            cfg.cases.clear();
            for (const std::string& item : split_csv(require_value("--cases"))) {
                cfg.cases.push_back(parse_case_kind(item));
            }
        } else if (arg == "--impls") {
            cfg.impls.clear();
            for (const std::string& item : split_csv(require_value("--impls"))) {
                cfg.impls.push_back(parse_exp_impl(item));
            }
        } else if (arg == "--modes") {
            cfg.modes.clear();
            for (const std::string& item : split_csv(require_value("--modes"))) {
                cfg.modes.push_back(parse_mode_kind(item));
            }
        } else if (arg == "--dist") {
            cfg.distribution = parse_distribution(require_value("--dist"));
        } else if (arg == "--check") {
            cfg.check = parse_bool_arg(require_value("--check"));
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }

    if (cfg.threads <= 0 || cfg.repeat <= 0 || cfg.warmup < 0 || cfg.slices <= 0) {
        throw std::invalid_argument("threads/repeat/slices must be positive and warmup must be non-negative");
    }
    if (cfg.cases.empty() || cfg.impls.empty() || cfg.modes.empty()) {
        throw std::invalid_argument("cases/impls/modes must not be empty");
    }
    return cfg;
}

bool is_last_latitude_window(int window) {
    const int window_row = window / StaticConfig::kWindowGridW;
    return window_row == StaticConfig::kWindowGridH - 1;
}

bool slice_masked(CaseKind kind, int slice) {
    if (kind == CaseKind::NoMask) {
        return false;
    }
    if (kind == CaseKind::Masked) {
        return true;
    }
    const int window = (slice / kHeads) % kWindows;
    return is_last_latitude_window(window);
}

void shifted_attention_col_range(int row, bool masked, int& col_begin, int& col_end) {
    if (row < 0 || row >= kValidTokens) {
        col_begin = 0;
        col_end = 0;
        return;
    }
    if (!masked) {
        col_begin = 0;
        col_end = kValidTokens;
        return;
    }

    constexpr int split_row = StaticConfig::kWindowH - StaticConfig::kWindowH / 2;
    constexpr int split_token = split_row * StaticConfig::kWindowW;
    const bool upper_region = (row / StaticConfig::kWindowW) < split_row;
    col_begin = upper_region ? 0 : split_token;
    col_end = upper_region ? split_token : kValidTokens;
}

std::size_t flash_p_tile_a_packed_offset(int row, int col) {
    return static_cast<std::size_t>(col / 2) * 2 * kTile +
           static_cast<std::size_t>(2 * row) +
           static_cast<std::size_t>(col % 2);
}

std::uint32_t hash32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

float score_scaled_value(int row, int col, DistributionKind distribution) {
    const std::uint32_t h =
        hash32(static_cast<std::uint32_t>(row) * 1315423911U ^
               static_cast<std::uint32_t>(col) * 2654435761U ^
               0x9e3779b9U);
    const float unit =
        static_cast<float>(h & 0x00ffffffU) / static_cast<float>(0x01000000U);
    const float centered = 2.0f * unit - 1.0f;
    const float wave =
        0.5f * std::sin(0.017f * static_cast<float>(row) + 0.031f * static_cast<float>(col)) +
        0.5f * std::cos(0.013f * static_cast<float>(row - col));
    float scale = 6.0f;
    if (distribution == DistributionKind::Wide) {
        scale = 20.0f;
    } else if (distribution == DistributionKind::Peaky) {
        scale = 40.0f;
    }
    return scale * (0.75f * centered + 0.25f * wave);
}

std::vector<std::uint16_t> build_score_tiles(DistributionKind distribution) {
    std::vector<std::uint16_t> tiles(
        static_cast<std::size_t>(kTileCount) * kTileCount * kTileElements,
        fuxi_nova::f32_to_bf16(0.0f));
    for (int qb_tile = 0; qb_tile < kTileCount; ++qb_tile) {
        for (int kb_tile = 0; kb_tile < kTileCount; ++kb_tile) {
            const std::size_t tile_base =
                (static_cast<std::size_t>(qb_tile) * kTileCount + kb_tile) * kTileElements;
            for (int r = 0; r < kTile; ++r) {
                const int row = qb_tile * kTile + r;
                for (int c = 0; c < kTile; ++c) {
                    const int col = kb_tile * kTile + c;
                    const float scaled = score_scaled_value(row, col, distribution);
                    tiles[tile_base + static_cast<std::size_t>(r) * kTile + c] =
                        fuxi_nova::f32_to_bf16(scaled / kAttentionScale);
                }
            }
        }
    }
    return tiles;
}

float fast_exp_bits(float x) {
    if (x <= -87.0f) {
        return 0.0f;
    }
    if (x >= 88.0f) {
        return std::numeric_limits<float>::infinity();
    }
    // Schraudolph-style bit approximation.  It is intentionally rough; Phase5A
    // uses it to quantify the speed/accuracy tradeoff before touching production.
    const float z = 12102203.0f * x + 1064866805.0f;
    const std::uint32_t bits = static_cast<std::uint32_t>(z);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float fast_pow2_int(int n) {
    if (n < -126) {
        return 0.0f;
    }
    if (n > 127) {
        return std::numeric_limits<float>::infinity();
    }
    const std::uint32_t bits = static_cast<std::uint32_t>(n + 127) << 23;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

int round_to_nearest_int(float x) {
    return x >= 0.0f ? static_cast<int>(x + 0.5f) : static_cast<int>(x - 0.5f);
}

float poly_exp5(float x) {
    if (x <= -87.33654475f) {
        return 0.0f;
    }
    if (x >= 88.72283936f) {
        return std::numeric_limits<float>::infinity();
    }

    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const int n = round_to_nearest_int(x * kInvLn2);
    const float r = x - static_cast<float>(n) * kLn2;
    const float p =
        1.0f +
        r * (1.0f +
             r * (0.5f +
                  r * (0.1666666716f +
                       r * (0.0416666679f +
                            r * 0.0083333338f))));
    return p * fast_pow2_int(n);
}

float poly_exp7(float x) {
    if (x <= -87.33654475f) {
        return 0.0f;
    }
    if (x >= 88.72283936f) {
        return std::numeric_limits<float>::infinity();
    }

    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const int n = round_to_nearest_int(x * kInvLn2);
    const float r = x - static_cast<float>(n) * kLn2;
    const float p =
        1.0f +
        r * (1.0f +
             r * (0.5f +
                  r * (0.1666666716f +
                       r * (0.0416666679f +
                            r * (0.0083333338f +
                                 r * (0.0013888889f +
                                      r * 0.0001984127f))))));
    return p * fast_pow2_int(n);
}

#if FUXI_NOVA_ENABLE_SVE
svfloat32_t sve_horner_step(svbool_t pg, float coeff, svfloat32_t r, svfloat32_t tail) {
    return svadd_f32_x(pg, svdup_n_f32(coeff), svmul_f32_x(pg, r, tail));
}

template <int Order>
svfloat32_t sve_poly_exp_vec(svbool_t pg, svfloat32_t x) {
    constexpr float kMinExpArg = -87.33654475f;
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const svfloat32_t scaled = svmul_f32_x(pg, x, svdup_n_f32(kInvLn2));
    const svbool_t non_negative = svcmpge_n_f32(pg, scaled, 0.0f);
    const svfloat32_t bias = svsel_f32(
        non_negative,
        svdup_n_f32(0.5f),
        svdup_n_f32(-0.5f));
    const svint32_t n = svcvt_s32_f32_x(pg, svadd_f32_x(pg, scaled, bias));
    const svfloat32_t nf = svcvt_f32_s32_x(pg, n);
    const svfloat32_t r = svsub_f32_x(pg, x, svmul_f32_x(pg, nf, svdup_n_f32(kLn2)));

    svfloat32_t p;
    if constexpr (Order == 5) {
        p = sve_horner_step(pg, 0.0416666679f, r, svdup_n_f32(0.0083333338f));
        p = sve_horner_step(pg, 0.1666666716f, r, p);
        p = sve_horner_step(pg, 0.5f, r, p);
        p = sve_horner_step(pg, 1.0f, r, p);
        p = sve_horner_step(pg, 1.0f, r, p);
    } else {
        p = sve_horner_step(pg, 0.0013888889f, r, svdup_n_f32(0.0001984127f));
        p = sve_horner_step(pg, 0.0083333338f, r, p);
        p = sve_horner_step(pg, 0.0416666679f, r, p);
        p = sve_horner_step(pg, 0.1666666716f, r, p);
        p = sve_horner_step(pg, 0.5f, r, p);
        p = sve_horner_step(pg, 1.0f, r, p);
        p = sve_horner_step(pg, 1.0f, r, p);
    }

    const svuint32_t exp_bits = svlsl_n_u32_x(
        pg,
        svreinterpret_u32_s32(svadd_s32_x(pg, n, svdup_n_s32(127))),
        23);
    const svfloat32_t pow2 = svreinterpret_f32_u32(exp_bits);
    const svfloat32_t out = svmul_f32_x(pg, p, pow2);
    const svbool_t active = svcmpgt_n_f32(pg, x, kMinExpArg);
    return svsel_f32(active, out, svdup_n_f32(0.0f));
}

svfloat32_t sve_fexpa_exp2_vec(svbool_t pg, svfloat32_t x) {
    constexpr float kMinExpArg = -87.33654475f;
    constexpr float kInvLn2 = 1.4426950216293335f;
    constexpr float kLn2Hi = 0.693145751953125f;
    constexpr float kLn2Lo = 1.428606765330187e-06f;
    constexpr float kShiftFexpa = 196735.0f;
    constexpr float kC0 = 1.000003695487976f;
    constexpr float kC1 = 0.5000003576278687f;

    // FEXPA keeps six fractional index bits, so z - shift is rounded to 1/64.
    const svfloat32_t z_raw = svadd_f32_x(
        pg,
        svmul_f32_x(pg, x, svdup_n_f32(kInvLn2)),
        svdup_n_f32(kShiftFexpa));
    const svfloat32_t z = svsel_f32(pg, z_raw, svdup_n_f32(kShiftFexpa));
    const svfloat32_t k = svsub_f32_x(pg, z, svdup_n_f32(kShiftFexpa));
    svfloat32_t r = svsub_f32_x(pg, x, svmul_f32_x(pg, k, svdup_n_f32(kLn2Hi)));
    r = svsub_f32_x(pg, r, svmul_f32_x(pg, k, svdup_n_f32(kLn2Lo)));

    const svfloat32_t scale = svexpa_f32(svreinterpret_u32_f32(z));
    const svfloat32_t poly = svmul_f32_x(
        pg,
        r,
        svadd_f32_x(pg, svdup_n_f32(kC0), svmul_f32_x(pg, r, svdup_n_f32(kC1))));
    const svfloat32_t out = svmul_f32_x(
        pg,
        scale,
        svadd_f32_x(pg, svdup_n_f32(1.0f), poly));
    const svbool_t active = svcmpgt_n_f32(pg, x, kMinExpArg);
    return svsel_f32(active, out, svdup_n_f32(0.0f));
}

template <int Order>
float compute_sve_poly_exp_values(
    const float* scores,
    int col_begin,
    int col_end,
    float new_max,
    float* values) {
    float sum = 0.0f;
    const int vl = static_cast<int>(svcntw());
    for (int col = col_begin; col < col_end; col += vl) {
        const svbool_t pg = svwhilelt_b32(col, col_end);
        const svfloat32_t score = svld1_f32(pg, scores + col);
        const svfloat32_t centered = svsub_f32_x(pg, score, svdup_n_f32(new_max));
        const svfloat32_t exp_value = sve_poly_exp_vec<Order>(pg, centered);
        svst1_f32(pg, values + col, exp_value);
        sum += svaddv_f32(pg, exp_value);
    }
    return sum;
}

float compute_sve_fexpa_exp2_values(
    const float* scores,
    int col_begin,
    int col_end,
    float new_max,
    float* values) {
    float sum = 0.0f;
    const int vl = static_cast<int>(svcntw());
    for (int col = col_begin; col < col_end; col += vl) {
        const svbool_t pg = svwhilelt_b32(col, col_end);
        const svfloat32_t score = svld1_f32(pg, scores + col);
        const svfloat32_t centered = svsub_f32_x(pg, score, svdup_n_f32(new_max));
        const svfloat32_t exp_value = sve_fexpa_exp2_vec(pg, centered);
        svst1_f32(pg, values + col, exp_value);
        sum += svaddv_f32(pg, exp_value);
    }
    return sum;
}

template <int Order>
void normalize_sve_prob_row(float* row, int col_begin, int col_end, float inv_sum) {
    const int vl = static_cast<int>(svcntw());
    for (int col = col_begin; col < col_end; col += vl) {
        const svbool_t pg = svwhilelt_b32(col, col_end);
        const svfloat32_t value = svld1_f32(pg, row + col);
        svst1_f32(pg, row + col, svmul_f32_x(pg, value, svdup_n_f32(inv_sum)));
    }
}
#endif

template <ExpImpl Impl>
struct ExpTraits;

template <>
struct ExpTraits<ExpImpl::ProdDouble> {
    using Acc = double;
    static Acc exp(Acc x) { return std::exp(x); }
    static Acc from_score(float x) { return static_cast<double>(x); }
};

template <>
struct ExpTraits<ExpImpl::FloatExpf> {
    using Acc = float;
    static Acc exp(Acc x) { return std::exp(x); }
    static Acc from_score(float x) { return x; }
};

template <>
struct ExpTraits<ExpImpl::PolyExp5> {
    using Acc = float;
    static Acc exp(Acc x) { return poly_exp5(x); }
    static Acc from_score(float x) { return x; }
};

template <>
struct ExpTraits<ExpImpl::PolyExp7> {
    using Acc = float;
    static Acc exp(Acc x) { return poly_exp7(x); }
    static Acc from_score(float x) { return x; }
};

template <>
struct ExpTraits<ExpImpl::FastExpBits> {
    using Acc = float;
    static Acc exp(Acc x) { return fast_exp_bits(x); }
    static Acc from_score(float x) { return x; }
};

bool mode_zero_p(ModeKind mode) {
    return mode == ModeKind::Full || mode == ModeKind::NoWrite ||
           mode == ModeKind::NoAccScale;
}

bool mode_write_p(ModeKind mode) {
    return mode == ModeKind::Full || mode == ModeKind::NoZero ||
           mode == ModeKind::NoAccScale;
}

bool mode_scale_acc(ModeKind mode) {
    return mode == ModeKind::Full || mode == ModeKind::NoZero ||
           mode == ModeKind::NoWrite;
}

WorkCount count_work(CaseKind kind, int slices) {
    WorkCount count;
    count.p_zero_elements =
        static_cast<std::uint64_t>(slices) * kTileCount * kTileCount * kTileElements;

    for (int slice = 0; slice < slices; ++slice) {
        const bool masked = slice_masked(kind, slice);
        for (int qb = 0; qb < kPaddedTokens; qb += kTile) {
            for (int kb = 0; kb < kPaddedTokens; kb += kTile) {
                for (int r = 0; r < kTile; ++r) {
                    const int row = qb + r;
                    if (row >= kValidTokens) {
                        continue;
                    }
                    int col_begin = 0;
                    int col_end = 0;
                    shifted_attention_col_range(row, masked, col_begin, col_end);
                    const int tile_col_begin = std::max(col_begin, kb);
                    const int tile_col_end = std::min(col_end, kb + kTile);
                    if (tile_col_begin >= tile_col_end) {
                        continue;
                    }
                    ++count.active_row_tiles;
                    count.active_elements +=
                        static_cast<std::uint64_t>(tile_col_end - tile_col_begin);
                }
            }
        }
    }
    return count;
}

template <ExpImpl Impl>
void run_softmax_slice(
    const std::vector<std::uint16_t>& score_tiles,
    bool masked,
    ModeKind mode,
    ThreadScratch& scratch,
    double& checksum) {
    using Traits = ExpTraits<Impl>;
    using Acc = typename Traits::Acc;
    const std::uint16_t zero = fuxi_nova::f32_to_bf16(0.0f);

    for (int qb = 0; qb < kPaddedTokens; qb += kTile) {
        std::fill(
            scratch.row_max.begin(),
            scratch.row_max.end(),
            -std::numeric_limits<float>::infinity());
        std::fill(scratch.row_sum.begin(), scratch.row_sum.end(), 0.0f);
        std::fill(scratch.o_acc.begin(), scratch.o_acc.end(), 0.0f);

        for (int kb = 0; kb < kPaddedTokens; kb += kTile) {
            if (mode_zero_p(mode)) {
                std::fill(scratch.p_packed.begin(), scratch.p_packed.end(), zero);
            }
            const int qb_tile = qb / kTile;
            const int kb_tile = kb / kTile;
            const std::uint16_t* score_tile =
                score_tiles.data() +
                (static_cast<std::size_t>(qb_tile) * kTileCount + kb_tile) * kTileElements;

            bool any_probability = false;
            for (int r = 0; r < kTile; ++r) {
                const int row = qb + r;
                if (row >= kValidTokens) {
                    continue;
                }

                int col_begin = 0;
                int col_end = 0;
                shifted_attention_col_range(row, masked, col_begin, col_end);
                const int tile_col_begin = std::max(col_begin, kb);
                const int tile_col_end = std::min(col_end, kb + kTile);
                if (tile_col_begin >= tile_col_end) {
                    continue;
                }

                const std::uint16_t* score_row = score_tile + static_cast<std::size_t>(r) * kTile;
                Acc tile_max = -std::numeric_limits<Acc>::infinity();
                for (int col = tile_col_begin; col < tile_col_end; ++col) {
                    const int c = col - kb;
                    const Acc score = Traits::from_score(
                        fuxi_nova::bf16_to_f32(score_row[c]) * kAttentionScale);
                    tile_max = std::max(tile_max, score);
                }

                const Acc old_max = Traits::from_score(scratch.row_max[static_cast<std::size_t>(r)]);
                const Acc old_sum = Traits::from_score(scratch.row_sum[static_cast<std::size_t>(r)]);
                const Acc new_max = std::max(old_max, tile_max);
                const Acc alpha =
                    old_sum == Acc(0) ? Acc(0) : Traits::exp(old_max - new_max);

                if (mode_scale_acc(mode) && alpha != Acc(1)) {
                    float* acc_row =
                        scratch.o_acc.data() + static_cast<std::size_t>(r) * kHeadDim;
                    for (int dim = 0; dim < kHeadDim; ++dim) {
                        acc_row[dim] = static_cast<float>(
                            static_cast<double>(acc_row[dim]) * static_cast<double>(alpha));
                    }
                }

                Acc new_sum = old_sum * alpha;
                for (int col = tile_col_begin; col < tile_col_end; ++col) {
                    const int c = col - kb;
                    const Acc score = Traits::from_score(
                        fuxi_nova::bf16_to_f32(score_row[c]) * kAttentionScale);
                    const Acc value = Traits::exp(score - new_max);
                    if (mode_write_p(mode)) {
                        scratch.p_packed[flash_p_tile_a_packed_offset(r, c)] =
                            fuxi_nova::f32_to_bf16(static_cast<float>(value));
                    }
                    new_sum += value;
                    any_probability = true;
                }

                scratch.row_max[static_cast<std::size_t>(r)] = static_cast<float>(new_max);
                scratch.row_sum[static_cast<std::size_t>(r)] = static_cast<float>(new_sum);
            }

            if (any_probability) {
                const std::size_t sample =
                    (static_cast<std::size_t>(qb_tile) * 193U +
                     static_cast<std::size_t>(kb_tile) * 17U) %
                    scratch.p_packed.size();
                checksum += scratch.row_sum[static_cast<std::size_t>(qb_tile % kTile)] +
                            scratch.row_max[static_cast<std::size_t>((kb_tile * 7) % kTile)] +
                            fuxi_nova::bf16_to_f32(scratch.p_packed[sample]);
            }
        }
    }
}

#if FUXI_NOVA_ENABLE_SVE
template <int Order>
void run_softmax_slice_sve_poly(
    const std::vector<std::uint16_t>& score_tiles,
    bool masked,
    ModeKind mode,
    ThreadScratch& scratch,
    double& checksum) {
    const std::uint16_t zero = fuxi_nova::f32_to_bf16(0.0f);

    for (int qb = 0; qb < kPaddedTokens; qb += kTile) {
        std::fill(
            scratch.row_max.begin(),
            scratch.row_max.end(),
            -std::numeric_limits<float>::infinity());
        std::fill(scratch.row_sum.begin(), scratch.row_sum.end(), 0.0f);
        std::fill(scratch.o_acc.begin(), scratch.o_acc.end(), 0.0f);

        for (int kb = 0; kb < kPaddedTokens; kb += kTile) {
            if (mode_zero_p(mode)) {
                std::fill(scratch.p_packed.begin(), scratch.p_packed.end(), zero);
            }
            const int qb_tile = qb / kTile;
            const int kb_tile = kb / kTile;
            const std::uint16_t* score_tile =
                score_tiles.data() +
                (static_cast<std::size_t>(qb_tile) * kTileCount + kb_tile) * kTileElements;

            bool any_probability = false;
            for (int r = 0; r < kTile; ++r) {
                const int row = qb + r;
                if (row >= kValidTokens) {
                    continue;
                }

                int col_begin = 0;
                int col_end = 0;
                shifted_attention_col_range(row, masked, col_begin, col_end);
                const int tile_col_begin = std::max(col_begin, kb);
                const int tile_col_end = std::min(col_end, kb + kTile);
                if (tile_col_begin >= tile_col_end) {
                    continue;
                }

                const int local_begin = tile_col_begin - kb;
                const int local_end = tile_col_end - kb;
                const std::uint16_t* score_row = score_tile + static_cast<std::size_t>(r) * kTile;
                float tile_max = -std::numeric_limits<float>::infinity();
                for (int c = local_begin; c < local_end; ++c) {
                    const float score = fuxi_nova::bf16_to_f32(score_row[c]) * kAttentionScale;
                    scratch.score_values[static_cast<std::size_t>(c)] = score;
                    tile_max = std::max(tile_max, score);
                }

                const float old_max = scratch.row_max[static_cast<std::size_t>(r)];
                const float old_sum = scratch.row_sum[static_cast<std::size_t>(r)];
                const float new_max = std::max(old_max, tile_max);
                const float alpha = old_sum == 0.0f ? 0.0f :
                    (Order == 5 ? poly_exp5(old_max - new_max) : poly_exp7(old_max - new_max));

                if (mode_scale_acc(mode) && alpha != 1.0f) {
                    float* acc_row =
                        scratch.o_acc.data() + static_cast<std::size_t>(r) * kHeadDim;
                    for (int dim = 0; dim < kHeadDim; ++dim) {
                        acc_row[dim] *= alpha;
                    }
                }

                const float tile_sum = compute_sve_poly_exp_values<Order>(
                    scratch.score_values.data(),
                    local_begin,
                    local_end,
                    new_max,
                    scratch.exp_values.data());
                float new_sum = old_sum * alpha + tile_sum;

                if (mode_write_p(mode)) {
                    for (int c = local_begin; c < local_end; ++c) {
                        scratch.p_packed[flash_p_tile_a_packed_offset(r, c)] =
                            fuxi_nova::f32_to_bf16(scratch.exp_values[static_cast<std::size_t>(c)]);
                    }
                }
                any_probability = true;

                scratch.row_max[static_cast<std::size_t>(r)] = new_max;
                scratch.row_sum[static_cast<std::size_t>(r)] = new_sum;
            }

            if (any_probability) {
                const std::size_t sample =
                    (static_cast<std::size_t>(qb_tile) * 193U +
                     static_cast<std::size_t>(kb_tile) * 17U) %
                    scratch.p_packed.size();
                checksum += scratch.row_sum[static_cast<std::size_t>(qb_tile % kTile)] +
                            scratch.row_max[static_cast<std::size_t>((kb_tile * 7) % kTile)] +
                            fuxi_nova::bf16_to_f32(scratch.p_packed[sample]);
            }
        }
    }
}

void run_softmax_slice_sve_fexpa_exp2(
    const std::vector<std::uint16_t>& score_tiles,
    bool masked,
    ModeKind mode,
    ThreadScratch& scratch,
    double& checksum) {
    const std::uint16_t zero = fuxi_nova::f32_to_bf16(0.0f);

    for (int qb = 0; qb < kPaddedTokens; qb += kTile) {
        std::fill(
            scratch.row_max.begin(),
            scratch.row_max.end(),
            -std::numeric_limits<float>::infinity());
        std::fill(scratch.row_sum.begin(), scratch.row_sum.end(), 0.0f);
        std::fill(scratch.o_acc.begin(), scratch.o_acc.end(), 0.0f);

        for (int kb = 0; kb < kPaddedTokens; kb += kTile) {
            if (mode_zero_p(mode)) {
                std::fill(scratch.p_packed.begin(), scratch.p_packed.end(), zero);
            }
            const int qb_tile = qb / kTile;
            const int kb_tile = kb / kTile;
            const std::uint16_t* score_tile =
                score_tiles.data() +
                (static_cast<std::size_t>(qb_tile) * kTileCount + kb_tile) * kTileElements;

            bool any_probability = false;
            for (int r = 0; r < kTile; ++r) {
                const int row = qb + r;
                if (row >= kValidTokens) {
                    continue;
                }

                int col_begin = 0;
                int col_end = 0;
                shifted_attention_col_range(row, masked, col_begin, col_end);
                const int tile_col_begin = std::max(col_begin, kb);
                const int tile_col_end = std::min(col_end, kb + kTile);
                if (tile_col_begin >= tile_col_end) {
                    continue;
                }

                const int local_begin = tile_col_begin - kb;
                const int local_end = tile_col_end - kb;
                const std::uint16_t* score_row = score_tile + static_cast<std::size_t>(r) * kTile;
                float tile_max = -std::numeric_limits<float>::infinity();
                for (int c = local_begin; c < local_end; ++c) {
                    const float score = fuxi_nova::bf16_to_f32(score_row[c]) * kAttentionScale;
                    scratch.score_values[static_cast<std::size_t>(c)] = score;
                    tile_max = std::max(tile_max, score);
                }

                const float old_max = scratch.row_max[static_cast<std::size_t>(r)];
                const float old_sum = scratch.row_sum[static_cast<std::size_t>(r)];
                const float new_max = std::max(old_max, tile_max);
                const float alpha =
                    old_sum == 0.0f ? 0.0f : poly_exp5(old_max - new_max);

                if (mode_scale_acc(mode) && alpha != 1.0f) {
                    float* acc_row =
                        scratch.o_acc.data() + static_cast<std::size_t>(r) * kHeadDim;
                    for (int dim = 0; dim < kHeadDim; ++dim) {
                        acc_row[dim] *= alpha;
                    }
                }

                const float tile_sum = compute_sve_fexpa_exp2_values(
                    scratch.score_values.data(),
                    local_begin,
                    local_end,
                    new_max,
                    scratch.exp_values.data());
                const float new_sum = old_sum * alpha + tile_sum;

                if (mode_write_p(mode)) {
                    for (int c = local_begin; c < local_end; ++c) {
                        scratch.p_packed[flash_p_tile_a_packed_offset(r, c)] =
                            fuxi_nova::f32_to_bf16(scratch.exp_values[static_cast<std::size_t>(c)]);
                    }
                }
                any_probability = true;

                scratch.row_max[static_cast<std::size_t>(r)] = new_max;
                scratch.row_sum[static_cast<std::size_t>(r)] = new_sum;
            }

            if (any_probability) {
                const std::size_t sample =
                    (static_cast<std::size_t>(qb_tile) * 193U +
                     static_cast<std::size_t>(kb_tile) * 17U) %
                    scratch.p_packed.size();
                checksum += scratch.row_sum[static_cast<std::size_t>(qb_tile % kTile)] +
                            scratch.row_max[static_cast<std::size_t>((kb_tile * 7) % kTile)] +
                            fuxi_nova::bf16_to_f32(scratch.p_packed[sample]);
            }
        }
    }
}

template <int Order>
BenchOnceResult bench_once_sve_poly_impl(
    const BenchConfig& cfg,
    CaseKind kind,
    ModeKind mode,
    fuxi_nova::ThreadTeam& team,
    const std::vector<std::uint16_t>& score_tiles,
    std::vector<ThreadScratch>& scratch_by_thread) {
    const int workers = team.size();
    std::vector<double> thread_ms(static_cast<std::size_t>(workers), 0.0);
    std::vector<double> checksum_by_thread(static_cast<std::size_t>(workers), 0.0);

    const auto wall_begin = Clock::now();
    team.run_indexed(workers, [&](int tid, int, int) {
        const auto thread_begin = Clock::now();
        ThreadScratch& scratch = scratch_by_thread[static_cast<std::size_t>(tid)];
        double local_checksum = 0.0;
        for (int task = tid; task < cfg.slices; task += workers) {
            run_softmax_slice_sve_poly<Order>(
                score_tiles,
                slice_masked(kind, task),
                mode,
                scratch,
                local_checksum);
        }
        const auto thread_end = Clock::now();
        thread_ms[static_cast<std::size_t>(tid)] = elapsed_ms(thread_begin, thread_end);
        checksum_by_thread[static_cast<std::size_t>(tid)] = local_checksum;
    });
    const auto wall_end = Clock::now();

    BenchOnceResult out;
    out.wall_ms = elapsed_ms(wall_begin, wall_end);
    out.thread_min_ms = *std::min_element(thread_ms.begin(), thread_ms.end());
    out.thread_max_ms = *std::max_element(thread_ms.begin(), thread_ms.end());
    out.thread_avg_ms =
        std::accumulate(thread_ms.begin(), thread_ms.end(), 0.0) /
        static_cast<double>(thread_ms.size());
    out.checksum = std::accumulate(checksum_by_thread.begin(), checksum_by_thread.end(), 0.0);
    g_sink += out.checksum;
    return out;
}

BenchOnceResult bench_once_sve_fexpa_exp2_impl(
    const BenchConfig& cfg,
    CaseKind kind,
    ModeKind mode,
    fuxi_nova::ThreadTeam& team,
    const std::vector<std::uint16_t>& score_tiles,
    std::vector<ThreadScratch>& scratch_by_thread) {
    const int workers = team.size();
    std::vector<double> thread_ms(static_cast<std::size_t>(workers), 0.0);
    std::vector<double> checksum_by_thread(static_cast<std::size_t>(workers), 0.0);

    const auto wall_begin = Clock::now();
    team.run_indexed(workers, [&](int tid, int, int) {
        const auto thread_begin = Clock::now();
        ThreadScratch& scratch = scratch_by_thread[static_cast<std::size_t>(tid)];
        double local_checksum = 0.0;
        for (int task = tid; task < cfg.slices; task += workers) {
            run_softmax_slice_sve_fexpa_exp2(
                score_tiles,
                slice_masked(kind, task),
                mode,
                scratch,
                local_checksum);
        }
        const auto thread_end = Clock::now();
        thread_ms[static_cast<std::size_t>(tid)] = elapsed_ms(thread_begin, thread_end);
        checksum_by_thread[static_cast<std::size_t>(tid)] = local_checksum;
    });
    const auto wall_end = Clock::now();

    BenchOnceResult out;
    out.wall_ms = elapsed_ms(wall_begin, wall_end);
    out.thread_min_ms = *std::min_element(thread_ms.begin(), thread_ms.end());
    out.thread_max_ms = *std::max_element(thread_ms.begin(), thread_ms.end());
    out.thread_avg_ms =
        std::accumulate(thread_ms.begin(), thread_ms.end(), 0.0) /
        static_cast<double>(thread_ms.size());
    out.checksum = std::accumulate(checksum_by_thread.begin(), checksum_by_thread.end(), 0.0);
    g_sink += out.checksum;
    return out;
}
#endif

template <ExpImpl Impl>
BenchOnceResult bench_once_impl(
    const BenchConfig& cfg,
    CaseKind kind,
    ModeKind mode,
    fuxi_nova::ThreadTeam& team,
    const std::vector<std::uint16_t>& score_tiles,
    std::vector<ThreadScratch>& scratch_by_thread) {
    const int workers = team.size();
    std::vector<double> thread_ms(static_cast<std::size_t>(workers), 0.0);
    std::vector<double> checksum_by_thread(static_cast<std::size_t>(workers), 0.0);

    const auto wall_begin = Clock::now();
    team.run_indexed(workers, [&](int tid, int, int) {
        const auto thread_begin = Clock::now();
        ThreadScratch& scratch = scratch_by_thread[static_cast<std::size_t>(tid)];
        double local_checksum = 0.0;
        for (int task = tid; task < cfg.slices; task += workers) {
            run_softmax_slice<Impl>(
                score_tiles,
                slice_masked(kind, task),
                mode,
                scratch,
                local_checksum);
        }
        const auto thread_end = Clock::now();
        thread_ms[static_cast<std::size_t>(tid)] = elapsed_ms(thread_begin, thread_end);
        checksum_by_thread[static_cast<std::size_t>(tid)] = local_checksum;
    });
    const auto wall_end = Clock::now();

    BenchOnceResult out;
    out.wall_ms = elapsed_ms(wall_begin, wall_end);
    out.thread_min_ms = *std::min_element(thread_ms.begin(), thread_ms.end());
    out.thread_max_ms = *std::max_element(thread_ms.begin(), thread_ms.end());
    out.thread_avg_ms =
        std::accumulate(thread_ms.begin(), thread_ms.end(), 0.0) /
        static_cast<double>(thread_ms.size());
    out.checksum = std::accumulate(checksum_by_thread.begin(), checksum_by_thread.end(), 0.0);
    g_sink += out.checksum;
    return out;
}

BenchOnceResult bench_once(
    ExpImpl impl,
    const BenchConfig& cfg,
    CaseKind kind,
    ModeKind mode,
    fuxi_nova::ThreadTeam& team,
    const std::vector<std::uint16_t>& score_tiles,
    std::vector<ThreadScratch>& scratch_by_thread) {
    switch (impl) {
        case ExpImpl::ProdDouble:
            return bench_once_impl<ExpImpl::ProdDouble>(
                cfg, kind, mode, team, score_tiles, scratch_by_thread);
        case ExpImpl::FloatExpf:
            return bench_once_impl<ExpImpl::FloatExpf>(
                cfg, kind, mode, team, score_tiles, scratch_by_thread);
        case ExpImpl::PolyExp5:
            return bench_once_impl<ExpImpl::PolyExp5>(
                cfg, kind, mode, team, score_tiles, scratch_by_thread);
        case ExpImpl::PolyExp7:
            return bench_once_impl<ExpImpl::PolyExp7>(
                cfg, kind, mode, team, score_tiles, scratch_by_thread);
        case ExpImpl::SvePolyExp5:
#if FUXI_NOVA_ENABLE_SVE
            return bench_once_sve_poly_impl<5>(
                cfg, kind, mode, team, score_tiles, scratch_by_thread);
#else
            throw std::runtime_error("sve_poly_exp5 requires -DFUXI_NOVA_ENABLE_SVE=ON");
#endif
        case ExpImpl::SvePolyExp7:
#if FUXI_NOVA_ENABLE_SVE
            return bench_once_sve_poly_impl<7>(
                cfg, kind, mode, team, score_tiles, scratch_by_thread);
#else
            throw std::runtime_error("sve_poly_exp7 requires -DFUXI_NOVA_ENABLE_SVE=ON");
#endif
        case ExpImpl::SveFexpaExp2:
#if FUXI_NOVA_ENABLE_SVE
            return bench_once_sve_fexpa_exp2_impl(
                cfg, kind, mode, team, score_tiles, scratch_by_thread);
#else
            throw std::runtime_error("sve_fexpa_exp2 requires -DFUXI_NOVA_ENABLE_SVE=ON");
#endif
        case ExpImpl::FastExpBits:
            return bench_once_impl<ExpImpl::FastExpBits>(
                cfg, kind, mode, team, score_tiles, scratch_by_thread);
    }
    throw std::logic_error("unhandled exp impl");
}

BenchResult bench_repeat(
    ExpImpl impl,
    const BenchConfig& cfg,
    CaseKind kind,
    ModeKind mode,
    fuxi_nova::ThreadTeam& team,
    const std::vector<std::uint16_t>& score_tiles,
    std::vector<ThreadScratch>& scratch_by_thread) {
    for (int i = 0; i < cfg.warmup; ++i) {
        (void)bench_once(impl, cfg, kind, mode, team, score_tiles, scratch_by_thread);
    }

    BenchResult out;
    for (int i = 0; i < cfg.repeat; ++i) {
        const BenchOnceResult once =
            bench_once(impl, cfg, kind, mode, team, score_tiles, scratch_by_thread);
        out.wall_ms += once.wall_ms;
        out.thread_avg_ms += once.thread_avg_ms;
        out.thread_min_ms += once.thread_min_ms;
        out.thread_max_ms += once.thread_max_ms;
        out.checksum += once.checksum;
    }
    const double inv = 1.0 / static_cast<double>(cfg.repeat);
    out.wall_ms *= inv;
    out.thread_avg_ms *= inv;
    out.thread_min_ms *= inv;
    out.thread_max_ms *= inv;
    out.checksum *= inv;
    return out;
}

template <ExpImpl Impl>
void compute_direct_distribution(
    const std::vector<std::uint16_t>& score_tiles,
    bool masked,
    std::vector<float>& probs) {
    using Traits = ExpTraits<Impl>;
    using Acc = typename Traits::Acc;
    probs.assign(static_cast<std::size_t>(kValidTokens) * kValidTokens, 0.0f);

    for (int row = 0; row < kValidTokens; ++row) {
        int col_begin = 0;
        int col_end = 0;
        shifted_attention_col_range(row, masked, col_begin, col_end);
        Acc row_max = -std::numeric_limits<Acc>::infinity();
        for (int col = col_begin; col < col_end; ++col) {
            const int qb_tile = row / kTile;
            const int kb_tile = col / kTile;
            const int r = row % kTile;
            const int c = col % kTile;
            const std::uint16_t* tile =
                score_tiles.data() +
                (static_cast<std::size_t>(qb_tile) * kTileCount + kb_tile) * kTileElements;
            const Acc score = Traits::from_score(
                fuxi_nova::bf16_to_f32(tile[static_cast<std::size_t>(r) * kTile + c]) *
                kAttentionScale);
            row_max = std::max(row_max, score);
        }

        Acc row_sum = 0;
        for (int col = col_begin; col < col_end; ++col) {
            const int qb_tile = row / kTile;
            const int kb_tile = col / kTile;
            const int r = row % kTile;
            const int c = col % kTile;
            const std::uint16_t* tile =
                score_tiles.data() +
                (static_cast<std::size_t>(qb_tile) * kTileCount + kb_tile) * kTileElements;
            const Acc score = Traits::from_score(
                fuxi_nova::bf16_to_f32(tile[static_cast<std::size_t>(r) * kTile + c]) *
                kAttentionScale);
            const Acc value = Traits::exp(score - row_max);
            probs[static_cast<std::size_t>(row) * kValidTokens + col] =
                static_cast<float>(value);
            row_sum += value;
        }

        const Acc inv_sum = row_sum > Acc(0) ? Acc(1) / row_sum : Acc(0);
        for (int col = col_begin; col < col_end; ++col) {
            float& value = probs[static_cast<std::size_t>(row) * kValidTokens + col];
            value = static_cast<float>(Traits::from_score(value) * inv_sum);
        }
    }
}

#if FUXI_NOVA_ENABLE_SVE
template <int Order>
void compute_direct_distribution_sve_poly(
    const std::vector<std::uint16_t>& score_tiles,
    bool masked,
    std::vector<float>& probs) {
    probs.assign(static_cast<std::size_t>(kValidTokens) * kValidTokens, 0.0f);
    std::vector<float> row_scores(static_cast<std::size_t>(kValidTokens), 0.0f);

    for (int row = 0; row < kValidTokens; ++row) {
        int col_begin = 0;
        int col_end = 0;
        shifted_attention_col_range(row, masked, col_begin, col_end);
        float row_max = -std::numeric_limits<float>::infinity();
        for (int col = col_begin; col < col_end; ++col) {
            const int qb_tile = row / kTile;
            const int kb_tile = col / kTile;
            const int r = row % kTile;
            const int c = col % kTile;
            const std::uint16_t* tile =
                score_tiles.data() +
                (static_cast<std::size_t>(qb_tile) * kTileCount + kb_tile) * kTileElements;
            const float score =
                fuxi_nova::bf16_to_f32(tile[static_cast<std::size_t>(r) * kTile + c]) *
                kAttentionScale;
            row_scores[static_cast<std::size_t>(col)] = score;
            row_max = std::max(row_max, score);
        }

        float* prob_row = probs.data() + static_cast<std::size_t>(row) * kValidTokens;
        const float row_sum = compute_sve_poly_exp_values<Order>(
            row_scores.data(),
            col_begin,
            col_end,
            row_max,
            prob_row);
        const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
        normalize_sve_prob_row<Order>(prob_row, col_begin, col_end, inv_sum);
    }
}

void compute_direct_distribution_sve_fexpa_exp2(
    const std::vector<std::uint16_t>& score_tiles,
    bool masked,
    std::vector<float>& probs) {
    probs.assign(static_cast<std::size_t>(kValidTokens) * kValidTokens, 0.0f);
    std::vector<float> row_scores(static_cast<std::size_t>(kValidTokens), 0.0f);

    for (int row = 0; row < kValidTokens; ++row) {
        int col_begin = 0;
        int col_end = 0;
        shifted_attention_col_range(row, masked, col_begin, col_end);
        float row_max = -std::numeric_limits<float>::infinity();
        for (int col = col_begin; col < col_end; ++col) {
            const int qb_tile = row / kTile;
            const int kb_tile = col / kTile;
            const int r = row % kTile;
            const int c = col % kTile;
            const std::uint16_t* tile =
                score_tiles.data() +
                (static_cast<std::size_t>(qb_tile) * kTileCount + kb_tile) * kTileElements;
            const float score =
                fuxi_nova::bf16_to_f32(tile[static_cast<std::size_t>(r) * kTile + c]) *
                kAttentionScale;
            row_scores[static_cast<std::size_t>(col)] = score;
            row_max = std::max(row_max, score);
        }

        float* prob_row = probs.data() + static_cast<std::size_t>(row) * kValidTokens;
        const float row_sum = compute_sve_fexpa_exp2_values(
            row_scores.data(),
            col_begin,
            col_end,
            row_max,
            prob_row);
        const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
        normalize_sve_prob_row<5>(prob_row, col_begin, col_end, inv_sum);
    }
}
#endif

void compute_distribution(
    ExpImpl impl,
    const std::vector<std::uint16_t>& score_tiles,
    bool masked,
    std::vector<float>& probs) {
    switch (impl) {
        case ExpImpl::ProdDouble:
            compute_direct_distribution<ExpImpl::ProdDouble>(score_tiles, masked, probs);
            return;
        case ExpImpl::FloatExpf:
            compute_direct_distribution<ExpImpl::FloatExpf>(score_tiles, masked, probs);
            return;
        case ExpImpl::PolyExp5:
            compute_direct_distribution<ExpImpl::PolyExp5>(score_tiles, masked, probs);
            return;
        case ExpImpl::PolyExp7:
            compute_direct_distribution<ExpImpl::PolyExp7>(score_tiles, masked, probs);
            return;
        case ExpImpl::SvePolyExp5:
#if FUXI_NOVA_ENABLE_SVE
            compute_direct_distribution_sve_poly<5>(score_tiles, masked, probs);
            return;
#else
            throw std::runtime_error("sve_poly_exp5 requires -DFUXI_NOVA_ENABLE_SVE=ON");
#endif
        case ExpImpl::SvePolyExp7:
#if FUXI_NOVA_ENABLE_SVE
            compute_direct_distribution_sve_poly<7>(score_tiles, masked, probs);
            return;
#else
            throw std::runtime_error("sve_poly_exp7 requires -DFUXI_NOVA_ENABLE_SVE=ON");
#endif
        case ExpImpl::SveFexpaExp2:
#if FUXI_NOVA_ENABLE_SVE
            compute_direct_distribution_sve_fexpa_exp2(score_tiles, masked, probs);
            return;
#else
            throw std::runtime_error("sve_fexpa_exp2 requires -DFUXI_NOVA_ENABLE_SVE=ON");
#endif
        case ExpImpl::FastExpBits:
            compute_direct_distribution<ExpImpl::FastExpBits>(score_tiles, masked, probs);
            return;
    }
}

CheckStats compare_probs(
    const std::vector<float>& got,
    const std::vector<float>& ref,
    bool masked) {
    CheckStats stats;
    double abs_sum = 0.0;
    double sq_sum = 0.0;

    for (int row = 0; row < kValidTokens; ++row) {
        int col_begin = 0;
        int col_end = 0;
        shifted_attention_col_range(row, masked, col_begin, col_end);
        double row_sum = 0.0;
        for (int col = col_begin; col < col_end; ++col) {
            const std::size_t idx = static_cast<std::size_t>(row) * kValidTokens + col;
            const double g = got[idx];
            const double r = ref[idx];
            if (!std::isfinite(g)) {
                ++stats.nonfinite;
            }
            const double abs_err = std::abs(g - r);
            const double rel = abs_err / std::max(std::abs(r), 1.0e-12);
            stats.max_abs = std::max(stats.max_abs, abs_err);
            stats.max_rel = std::max(stats.max_rel, rel);
            abs_sum += abs_err;
            sq_sum += abs_err * abs_err;
            row_sum += g;
            ++stats.count;
        }
        stats.row_sum_max_abs = std::max(stats.row_sum_max_abs, std::abs(row_sum - 1.0));
    }

    if (stats.count > 0) {
        stats.mean_abs = abs_sum / static_cast<double>(stats.count);
        stats.rmse = std::sqrt(sq_sum / static_cast<double>(stats.count));
    }
    return stats;
}

void print_check_lines(
    const std::vector<std::uint16_t>& score_tiles,
    const std::vector<ExpImpl>& impls) {
    std::vector<float> ref_nomask;
    std::vector<float> ref_masked;
    compute_distribution(ExpImpl::ProdDouble, score_tiles, false, ref_nomask);
    compute_distribution(ExpImpl::ProdDouble, score_tiles, true, ref_masked);

    std::cout << std::scientific << std::setprecision(6);
    for (ExpImpl impl : impls) {
        std::vector<float> got;
        compute_distribution(impl, score_tiles, false, got);
        CheckStats stats = compare_probs(got, ref_nomask, false);
        std::cout << "phase5a_check case=nomask impl=" << exp_impl_name(impl)
                  << " count=" << stats.count
                  << " nonfinite=" << stats.nonfinite
                  << " max_abs=" << stats.max_abs
                  << " mean_abs=" << stats.mean_abs
                  << " rmse=" << stats.rmse
                  << " max_rel=" << stats.max_rel
                  << " row_sum_max_abs=" << stats.row_sum_max_abs
                  << "\n";

        compute_distribution(impl, score_tiles, true, got);
        stats = compare_probs(got, ref_masked, true);
        std::cout << "phase5a_check case=masked impl=" << exp_impl_name(impl)
                  << " count=" << stats.count
                  << " nonfinite=" << stats.nonfinite
                  << " max_abs=" << stats.max_abs
                  << " mean_abs=" << stats.mean_abs
                  << " rmse=" << stats.rmse
                  << " max_rel=" << stats.max_rel
                  << " row_sum_max_abs=" << stats.row_sum_max_abs
                  << "\n";
    }
}

void print_result_line(
    const BenchConfig& cfg,
    CaseKind kind,
    ExpImpl impl,
    ModeKind mode,
    const WorkCount& work,
    const BenchResult& result) {
    const double per_slice_us = result.wall_ms * 1000.0 / static_cast<double>(cfg.slices);
    const double elems_per_s =
        static_cast<double>(work.active_elements) / (result.wall_ms * 1.0e-3);
    const double melem_per_s = elems_per_s / 1.0e6;
    const double imbalance =
        result.thread_avg_ms > 0.0 ? result.thread_max_ms / result.thread_avg_ms : 0.0;
    const double p_zero_mib =
        static_cast<double>(work.p_zero_elements * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double p_write_mib =
        static_cast<double>(work.active_elements * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double acc_scale_mib =
        static_cast<double>(work.active_row_tiles * kHeadDim * sizeof(float) * 2ULL) /
        (1024.0 * 1024.0);

    std::cout << std::fixed << std::setprecision(6)
              << "phase5a_result case=" << case_name(kind)
              << " impl=" << exp_impl_name(impl)
              << " mode=" << mode_name(mode)
              << " wall_ms=" << result.wall_ms
              << " thread_avg_ms=" << result.thread_avg_ms
              << " thread_min_ms=" << result.thread_min_ms
              << " thread_max_ms=" << result.thread_max_ms
              << " thread_max_over_avg=" << imbalance
              << " per_slice_us=" << per_slice_us
              << " active_elements=" << work.active_elements
              << " active_row_tiles=" << work.active_row_tiles
              << " melem_per_s=" << melem_per_s
              << " p_zero_mib=" << p_zero_mib
              << " p_write_mib=" << p_write_mib
              << " acc_scale_rw_mib=" << acc_scale_mib
              << " checksum=" << result.checksum
              << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const BenchConfig cfg = parse_args(argc, argv);
        std::cout << "phase5a_attention_softmax_bench"
                  << " threads=" << cfg.threads
                  << " repeat=" << cfg.repeat
                  << " warmup=" << cfg.warmup
                  << " slices=" << cfg.slices
                  << " cases=" << join_names(cfg.cases)
                  << " impls=" << join_names(cfg.impls)
                  << " modes=" << join_names(cfg.modes)
                  << " dist=" << distribution_name(cfg.distribution)
                  << " check=" << (cfg.check ? 1 : 0)
                  << " valid_tokens=" << kValidTokens
                  << " padded_tokens=" << kPaddedTokens
                  << " tile=" << kTile
                  << " heads=" << kHeads
                  << " windows=" << kWindows
                  << " head_dim=" << kHeadDim
                  << " attention_scale=" << kAttentionScale
                  << " sve=" << FUXI_NOVA_ENABLE_SVE
#if FUXI_NOVA_ENABLE_SVE
                  << " svcntw=" << svcntw()
#endif
                  << "\n";

        const std::vector<std::uint16_t> score_tiles = build_score_tiles(cfg.distribution);
        if (cfg.check) {
            print_check_lines(score_tiles, cfg.impls);
        }

        fuxi_nova::ThreadTeam team(cfg.threads);
        std::cout << "phase5a_thread_team size=" << team.size()
                  << " pinning=" << (team.worker_pinning_enabled() ? 1 : 0)
                  << " pin_map=" << team.worker_pin_map_string()
                  << "\n";

        std::vector<ThreadScratch> scratch_by_thread(static_cast<std::size_t>(team.size()));
        for (CaseKind kind : cfg.cases) {
            const WorkCount work = count_work(kind, cfg.slices);
            std::cout << "phase5a_work case=" << case_name(kind)
                      << " slices=" << cfg.slices
                      << " active_elements=" << work.active_elements
                      << " active_row_tiles=" << work.active_row_tiles
                      << " p_zero_elements=" << work.p_zero_elements
                      << "\n";
            for (ExpImpl impl : cfg.impls) {
                for (ModeKind mode : cfg.modes) {
                    const BenchResult result =
                        bench_repeat(impl, cfg, kind, mode, team, score_tiles, scratch_by_thread);
                    print_result_line(cfg, kind, impl, mode, work, result);
                }
            }
        }

        if (team.thread_timing_enabled()) {
            std::cout << "phase5a_thread_timing "
                      << team.thread_timing_summary_string() << "\n";
        }
        std::cout << "phase5a_sink=" << std::fixed << std::setprecision(6)
                  << static_cast<double>(g_sink) << "\n";
    } catch (const std::exception& ex) {
        std::cerr << "attention_softmax_bench failed: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
