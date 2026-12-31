#include "cli/report.h"

#include <array>
#include <cstdio>
#include <iomanip>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace mf::cli {
namespace {
// Longest name of the profile and a gap
constexpr int name_width = 28;

std::string print(const char* format, double value) {
    std::array<char, 64> text{};
    std::snprintf(text.data(), text.size(), format, value);
    return text.data();
}

// Three significant digits
std::string digits(double value) {
    return print(value < 9.995 ? "%.2f" : value < 99.95 ? "%.1f" : "%.0f", value);
}

// Divide by the step until the value fits to a unit
template<std::size_t N>
std::string with_unit(double value, double step, const std::array<const char*, N>& units) {
    std::size_t unit = 0;
    while (value >= step && unit + 1 < N) { value /= step; ++unit; }
    return digits(value) + ' ' + units[unit];
}
} // namespace

OutputFormat default_output_format() {
#if defined(_WIN32)
    const bool terminal = _isatty(_fileno(stdout)) != 0;
#else
    const bool terminal = isatty(STDOUT_FILENO) != 0;
#endif
    return terminal ? OutputFormat::Text : OutputFormat::Raw;
}

Report::Report(std::ostream& out, OutputFormat format) : out_(out), text_(format == OutputFormat::Text) {
    // Show every line immediately, a factorization can take minutes
    out_ << std::unitbuf << std::setprecision(9);
}

void Report::title(const std::string& text) {
    if (text_) { out_ << text << '\n'; }
}

void Report::section(const std::string& name) {
    if (text_) { out_ << '\n' << name << '\n'; }
}

void Report::line(const char* label, const std::string& value, const std::string& note) {
    if (!text_ || !label) { return; }
    out_ << "  " << std::left << std::setw(name_width) << label << value;
    if (!note.empty()) { out_ << "  (" << note << ')'; }
    out_ << '\n';
}

template<class T>
void Report::raw(const char* key, const T& value) {
    if (!text_ && key) { out_ << key << '=' << value << '\n'; }
}

void Report::text(const char* label, const char* key, const std::string& value) {
    line(label, value);
    raw(key, value);
}

void Report::count(const char* label, const char* key, std::size_t value, const std::string& note) {
    line(label, format_count(value), note);
    raw(key, value);
}

void Report::seconds(const char* label, const char* key, double value, const std::string& note) {
    line(label, format_seconds(value), note);
    raw(key, value);
}

void Report::operations(const char* label, const char* key, double value) {
    line(label, with_unit<6>(value, 1000.0, {"Flop", "kFlop", "MFlop", "GFlop", "TFlop", "PFlop"}));
    raw(key, value);
}

void Report::bytes(const char* label, const char* key, double value) {
    line(label, with_unit<5>(value, 1024.0, {"B", "KiB", "MiB", "GiB", "TiB"}));
    raw(key, value);
}

void Report::scientific(const char* label, const char* key, double value) {
    line(label, print("%.1e", value));
    raw(key, value);
}

void Report::profile(const Profile& profile) {
    section("Profile, summed over the threads");
    for (int i = static_cast<int>(Phase::Adjacency); i < static_cast<int>(Phase::Count); ++i) {
        const auto   phase = static_cast<Phase>(i);
        const double value = profile.seconds(phase);
        if (value > 0.0) { seconds(Profile::name(phase), ("profile_" + std::string(Profile::name(phase)) + "_s").c_str(), value); }
    }
    for (int i = 0; i < static_cast<int>(Counter::Count); ++i) {
        const auto counter = static_cast<Counter>(i);
        const auto value   = profile.count(counter);
        if (value > 0) { count(Profile::name(counter), ("profile_" + std::string(Profile::name(counter))).c_str(), value); }
    }
}

std::string Report::format_count(std::size_t value) {
    std::string text = std::to_string(value);
    for (int i = static_cast<int>(text.size()) - 3; i > 0; i -= 3) { text.insert(i, ","); }
    return text;
}

std::string Report::format_seconds(double value) {
    if (value < 1e-3) { return digits(value * 1e6) + " us"; }
    if (value < 1.0) { return digits(value * 1e3) + " ms"; }
    return digits(value) + " s";
}

} // namespace mf::cli
