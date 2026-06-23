#include "../include/fraud_engine/feature_extractor.h"
#include <cmath>
#include <stdexcept>

namespace fraud_engine {

FeatureExtractor::FeatureExtractor(const ScalerParams& scaler_params)
    : scaler_(scaler_params) {}

FeatureVector FeatureExtractor::extract(const Transaction& transaction) const {
    if (transaction.features.size() != scaler_.means.size()) {
        throw std::runtime_error("Feature count mismatch");
    }

    FeatureVector result(scaler_.means.size());
    result.transaction_id = std::stoll(transaction.id);

    for (size_t i = 0; i < transaction.features.size(); ++i) {
        result.values[i] = normalize_feature(transaction.features[i], i);
    }

    return result;
}

std::vector<FeatureVector> FeatureExtractor::extract_batch(
    const std::vector<Transaction>& transactions) const {

    std::vector<FeatureVector> results;
    results.reserve(transactions.size());

    for (const auto& txn : transactions) {
        results.push_back(extract(txn));
    }

    return results;
}

void FeatureExtractor::set_scaler(const ScalerParams& scaler_params) {
    scaler_ = scaler_params;
}

double FeatureExtractor::normalize_feature(
    double value,
    size_t feature_idx) const {

    if (feature_idx >= scaler_.means.size()) {
        return 0.0;
    }

    if (scaler_.scaler_type == "standard") {
        // (x - mean) / std
        double std = scaler_.stds[feature_idx];
        if (std < 1e-10) std = 1.0;  // Avoid division by zero
        return (value - scaler_.means[feature_idx]) / std;
    }
    else if (scaler_.scaler_type == "robust") {
        // (x - median) / IQR
        double iqr = scaler_.iqr[feature_idx];
        if (iqr < 1e-10) iqr = 1.0;
        return (value - scaler_.means[feature_idx]) / iqr;
    }

    return value;  // No normalization
}

}  // namespace fraud_engine
