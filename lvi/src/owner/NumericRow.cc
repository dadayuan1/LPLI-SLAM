// LVI local mapping, 2026-12-29. Adapted from the Oxford point observation exporter.
#include "NumericRow.h"
#include <charconv>
#include <initializer_list>
#include <stdexcept>
#include <system_error>

namespace point_rows {
std::string observation(std::uint64_t map, std::uint64_t kf, std::uint64_t id,
                        double u, double v, double sigma, double x, double y, double z,
                        std::size_t feature) {
    // Match LviBaExport::row() in the default C locale, including signed zero.
    // Return just the fields. The caller owns row ordering and line endings.
    char row[320];
    char* next = row;
    char* const end = row + sizeof(row);
    auto append = [&](std::to_chars_result r) {
        if (r.ec != std::errc{} || r.ptr == end)
            throw std::length_error("point export row");
        next = r.ptr;
        *next++ = ',';
    };
    for (auto value : {map, kf, id}) append(std::to_chars(next, end, value));
    for (auto value : {u, v, sigma, x, y, z})
        append(std::to_chars(next, end, value, std::chars_format::general, 17));
    append(std::to_chars(next, end, feature));
    return std::string(row, next - 1);
}
} // namespace point_rows
