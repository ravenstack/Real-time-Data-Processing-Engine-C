#pragma once
#include "realtime_engine/types.h"  // struct
#include <filesystem>
#include <memory>
#include <vector>

namespace realtime_engine {

class Processor {
public:
    // stats de processamento
    struct Stats {
        std::size_t total_events{0};
        double min_temp{std::numeric_limits<double>::max()};
        double max_temp{std::numeric_limits<double>::lowest()};
    };

    // simula stream
    Stats process_csv(const std::filesystem::path& csv_path);

private:
    SensorData parse_line(const std::string& line) const;
};

}
