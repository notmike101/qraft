#pragma once
#include <charconv>
#include <string_view>
#include <stdexcept>
#include <cstddef>

// All sizes on the command line are whole MiB. Preserve the original
// floors when a benchmark supplies no overrides.
struct HostBudget {
    static constexpr size_t unit = 1ull << 20;
    static constexpr int minDevice = 640, minHost = 16 * 1024;
    int deviceMiB = minDevice, hostMiB = minHost;
    bool overlap = false;

    static int number(std::string_view text, int low, int high, const char *error) {
        int value = 0;
        auto end = text.data() + text.size();
        auto result = std::from_chars(text.data(), end, value);
        if (result.ec != std::errc{} || result.ptr != end || value < low || value > high)
            throw std::invalid_argument(error);
        return value;
    }

    void deviceFloor(std::string_view text) {
        deviceMiB = number(text, minDevice, 1048576, "min-free-vram-mib must be at least 640");
    }
    void hostFloor(std::string_view text) {
        hostMiB = number(text, minHost, 1048576, "min-free-ram-mib must be at least 16384");
    }
    size_t deviceBytes() const { return deviceMiB * unit; }
    size_t hostBytes() const { return hostMiB * unit; }
    bool hostFits(size_t available, size_t pinned) const {
        return available > pinned && available - pinned > hostBytes();
    }
    // Roles for each layer stay consecutive. Storage is always assigned
    // in model order, regardless of the order used for data movement.
    int loadLayer(int step, int hostLayers) const { return overlap ? (step + hostLayers) % 40 : step; }
};
