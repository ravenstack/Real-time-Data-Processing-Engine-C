#pragma once

#include "types.h"
#include <vector>
#include <string>

namespace fraud_engine {

class FeatureExtractor {
public:
    explicit FeatureExtractor(const ScalerParams& scaler_params);

    // Extract and normalize features from transaction
    FeatureVector extract(const Transaction& transaction) const;

    // Batch extract
    std::vector<FeatureVector> extract_batch(
        const std::vector<Transaction>& transactions
    ) const;

    // Update scaler
    void set_scaler(const ScalerParams& scaler_params);

    // Getters
    const ScalerParams& get_scaler() const { return scaler_; }
    size_t n_features() const { return scaler_.means.size(); }

private:
    ScalerParams scaler_;

    // Normalize single feature using scaler
    double normalize_feature(
        double value,
        size_t feature_idx
    ) const;
};

}  // namespace fraud_engine
