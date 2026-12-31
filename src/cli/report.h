#pragma once

#include "femf/profile.h"

#include <cstddef>
#include <ostream>
#include <string>

namespace mf::cli {

// Text  : aligned sections with units, for reading
// Raw   : one key=value per line, for scripts
enum class OutputFormat { Text, Raw };

// Text on a terminal, Raw in a pipe or file
OutputFormat default_output_format();

// Report of a solver run in one of the two formats. Every value has a label for
// the text and a key for the raw output. Without a key it is only in the text,
// without a label only in the raw output.
class Report {
public:
    Report(std::ostream& out, OutputFormat format);

    void title(const std::string& text);
    void section(const std::string& name);

    void text(const char* label, const char* key, const std::string& value);
    void count(const char* label, const char* key, std::size_t value, const std::string& note = "");
    void seconds(const char* label, const char* key, double value, const std::string& note = "");
    void operations(const char* label, const char* key, double value);
    void bytes(const char* label, const char* key, double value);
    void scientific(const char* label, const char* key, double value);
    void profile(const Profile& profile);

    static std::string format_count(std::size_t value);  // 13,965
    static std::string format_seconds(double value);     // 44.6 ms

private:
    void line(const char* label, const std::string& value, const std::string& note = "");
    template<class T> void raw(const char* key, const T& value);

    std::ostream& out_;
    bool          text_;
};

} // namespace mf::cli
