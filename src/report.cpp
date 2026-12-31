#include "report.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace mf {
namespace {
bool stdout_is_terminal() {
#if defined(_WIN32)
    return _isatty(_fileno(stdout)) != 0;
#else
    return isatty(STDOUT_FILENO) != 0;
#endif
}

std::string print(const char* format, double value) {
    std::array<char, 64> text{};
    std::snprintf(text.data(), text.size(), format, value);
    return text.data();
}

// Three significant digits
std::string digits(double value) {
    return print(value < 9.995 ? "%.2f" : value < 99.95 ? "%.1f" : "%.0f", value);
}

std::string pad_left(const std::string& text, std::size_t width) {
    return text.size() < width ? std::string(width - text.size(), ' ') + text : text;
}

std::string pad_right(const std::string& text, std::size_t width) {
    return text.size() < width ? text + std::string(width - text.size(), ' ') : text;
}
} // namespace

OutputFormat take_output_format(int& argc, char** argv) {
    auto format = stdout_is_terminal() ? OutputFormat::Text : OutputFormat::Raw;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) != "--output") { continue; }
        const std::string value = i + 1 < argc ? argv[i + 1] : "";
        if (value == "text") { format = OutputFormat::Text; }
        else if (value == "raw") { format = OutputFormat::Raw; }
        else { throw std::runtime_error("--output expects text or raw"); }
        for (int j = i + 2; j < argc; ++j) { argv[j - 2] = argv[j]; }
        argc -= 2;
        --i;
    }
    return format;
}

void Report::title(const std::string& text) { out_ << text << '\n'; }

void Report::section(const std::string& name) { out_ << '\n' << name << '\n'; }

void Report::field(const std::string& name, const std::string& value, const std::string& note) {
    out_ << "  " << pad_right(name, name_width) << value;
    if (!note.empty()) { out_ << "  (" << note << ')'; }
    out_ << '\n';
}

void Report::header(const std::vector<std::string>& names) { row(names); }

void Report::row(const std::vector<std::string>& values) {
    out_ << "  ";
    for (std::size_t i = 0; i < values.size(); ++i) {
        out_ << (i == 0 ? pad_right(values[i], 8) : pad_left(values[i], column_width));
    }
    out_ << '\n';
}

std::string Report::count(double value) {
    std::string text = print("%.0f", value);
    for (int i = static_cast<int>(text.size()) - 3; i > (value < 0 ? 1 : 0); i -= 3) { text.insert(i, ","); }
    return text;
}

std::string Report::seconds(double value) {
    if (value < 1e-3) { return digits(value * 1e6) + " us"; }
    if (value < 1.0) { return digits(value * 1e3) + " ms"; }
    return digits(value) + " s";
}

std::string Report::operations(double value) {
    const char* const units[] = {"Flop", "kFlop", "MFlop", "GFlop", "TFlop", "PFlop"};
    int unit = 0;
    while (value >= 1000.0 && unit < 5) { value /= 1000.0; ++unit; }
    return digits(value) + ' ' + units[unit];
}

std::string Report::bytes(double value) {
    const char* const units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    int unit = 0;
    while (value >= 1024.0 && unit < 4) { value /= 1024.0; ++unit; }
    return digits(value) + ' ' + units[unit];
}

std::string Report::scientific(double value) { return print("%.1e", value); }

std::string Report::dimensions(int rows, int columns) { return count(rows) + " x " + count(columns); }

} // namespace mf
