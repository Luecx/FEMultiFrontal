#pragma once

#include <cstddef>
#include <ostream>
#include <string>
#include <vector>

namespace mf {

// Text  : aligned sections and tables with units, for reading
// Raw   : key=value lines, for scripts
enum class OutputFormat { Text, Raw };

// Take "--output text|raw" out of the command line. Without the option the
// format is Text on a terminal and Raw in a pipe or file, so scripts that read
// the output keep working.
OutputFormat take_output_format(int& argc, char** argv);

// Readable report of a solver run
class Report {
public:
    explicit Report(std::ostream& out) : out_(out) {}

    void title(const std::string& text);
    void section(const std::string& name);
    void field(const std::string& name, const std::string& value, const std::string& note = "");

    // Table inside a section
    void header(const std::vector<std::string>& names);
    void row(const std::vector<std::string>& values);

    static std::string count(double value);          // 13,965
    static std::string seconds(double value);        // 44.6 ms
    static std::string operations(double value);     // 61.2 GFlop
    static std::string bytes(double value);          // 1.05 GiB
    static std::string scientific(double value);     // 7.8e-15
    static std::string dimensions(int rows, int columns);

private:
    static constexpr int name_width   = 20;
    static constexpr int column_width = 12;
    std::ostream& out_;
};

} // namespace mf
