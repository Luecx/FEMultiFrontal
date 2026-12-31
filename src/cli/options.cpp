#include "cli/options.h"

#include <cmath>
#include <stdexcept>

namespace mf::cli {

const char* const usage =
R"(Usage: mfsolve MATRIX [options]
       mfsolve MATRIX --convert OUTPUT.femf [--matrix-type symmetric|general]

MATRIX is a Matrix Market file (.mtx) or a binary matrix (.femf).

Method
  --matrix-type spd         Cholesky (LLT), the default
  --matrix-type symmetric   LDLT for indefinite and singular matrices
  --matrix-type general     LU
  --factorization qr        QR, also for rectangular matrices

Options
  --threads N               number of threads (1)
  --ordering nd|natural     fill-reducing ordering (nd)
  --block-size N            columns per dense panel
  --supernode-size N        largest number of merged columns
  --rank-tolerance R        smaller values count as zero, not for LLT
  --pivot-tolerance R       threshold for stable pivots (0.01), LDLT and LU
  --minimum-norm            minimum norm solution, only QR
  --analyze-only            stop after the symbolic analysis
  --profile                 show how long each part of the solver takes
  --output text|raw         readable report or key=value lines
                            (text on a terminal, otherwise raw)
  --help, -h                show this text
)";

namespace {
int positive_integer(const std::string& option, const std::string& text) {
    std::size_t end = 0;
    int value = 0;
    try { value = std::stoi(text, &end); } catch (const std::exception&) { end = 0; }
    if (end == 0 || end != text.size() || value < 1) { throw std::runtime_error(option + " expects a positive integer"); }
    return value;
}

double positive_number(const std::string& option, const std::string& text) {
    std::size_t end = 0;
    double value = 0.0;
    try { value = std::stod(text, &end); } catch (const std::exception&) { end = 0; }
    if (end == 0 || end != text.size() || !std::isfinite(value) || value <= 0.0) {
        throw std::runtime_error(option + " expects a positive number");
    }
    return value;
}
} // namespace

Options parse_options(int argc, char** argv) {
    Options options;
    options.output = default_output_format();
    std::string type = "spd";
    bool type_given = false;
    bool qr = false;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 == argc) { throw std::runtime_error(option + " expects a value"); }
            return argv[++i];
        };
        const auto choice = [&](const std::string& first, const std::string& second) {
            const std::string text = value();
            if (text != first && text != second) { throw std::runtime_error(option + " expects " + first + " or " + second); }
            return text == second;
        };
        if (option == "--help" || option == "-h") { options.help = true; return options; }
        else if (option == "--matrix-type") { type = value(); type_given = true; }
        else if (option == "--factorization") {
            if (value() != "qr") { throw std::runtime_error("--factorization expects qr"); }
            qr = true;
        }
        else if (option == "--convert") { options.convert_to = value(); }
        else if (option == "--threads") { options.threads = positive_integer(option, value()); }
        else if (option == "--ordering") { options.natural = choice("nd", "natural"); }
        else if (option == "--block-size") { options.block_size = positive_integer(option, value()); }
        else if (option == "--supernode-size") { options.supernode_size = positive_integer(option, value()); }
        else if (option == "--rank-tolerance") { options.rank_tolerance = positive_number(option, value()); }
        else if (option == "--pivot-tolerance") { options.pivot_tolerance = positive_number(option, value()); }
        else if (option == "--minimum-norm") { options.minimum_norm = true; }
        else if (option == "--analyze-only") { options.analyze_only = true; }
        else if (option == "--profile") { options.profile = true; }
        else if (option == "--output") { options.output = choice("text", "raw") ? OutputFormat::Raw : OutputFormat::Text; }
        else if (option.starts_with("--")) { throw std::runtime_error("Unknown option: " + option); }
        else if (options.matrix.empty()) { options.matrix = option; }
        else { throw std::runtime_error("More than one matrix given: " + option); }
    }
    if (options.matrix.empty()) { throw std::runtime_error("No matrix given, see --help"); }

    if (type == "spd") { options.method = Factorization::LLT; }
    else if (type == "symmetric") { options.method = Factorization::LDLT; }
    else if (type == "general") { options.method = Factorization::LU; }
    else { throw std::runtime_error("--matrix-type expects spd, symmetric or general"); }
    if (qr) {
        if (type_given && type != "general") { throw std::runtime_error("QR reads the matrix as general"); }
        options.method = Factorization::QR;
    }

    const bool pivoted = options.method == Factorization::LDLT || options.method == Factorization::LU;
    if (options.rank_tolerance != 0.0 && options.method == Factorization::LLT) {
        throw std::runtime_error("--rank-tolerance is not available for LLT");
    }
    if (options.pivot_tolerance != 0.0 && !pivoted) {
        throw std::runtime_error("--pivot-tolerance is only available for LDLT and LU");
    }
    if (options.minimum_norm && !qr) { throw std::runtime_error("--minimum-norm is only available for QR"); }
    return options;
}

} // namespace mf::cli
