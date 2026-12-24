// Copyright 2021 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "lyra/noise_estimator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "absl/memory/memory.h"
#include "absl/types/span.h"
#include "audio/dsp/signal_vector_util.h"
#include "glog/logging.h"  // IWYU pragma: keep
#include "lyra/log_mel_spectrogram_extractor_impl.h"

namespace chromemedia {
namespace codec {
namespace {

constexpr float kPowDiff = 0.3f;
constexpr float kBoundFactor = 0.9f;

}  // namespace

std::unique_ptr<NoiseEstimator> NoiseEstimator::Create(
    int sample_rate_hz, int num_samples_per_hop, int num_samples_per_window,
    int num_features) {
  const float kNumSecondsPerHop =
      static_cast<float>(num_samples_per_hop) / sample_rate_hz;

  auto log_mel_spectrogram_extractor = LogMelSpectrogramExtractorImpl::Create(
      sample_rate_hz, num_samples_per_hop, num_samples_per_window,
      num_features);
  if (log_mel_spectrogram_extractor == nullptr) {
    LOG(ERROR) << "Could not create LogMelSpectrogramExtractorImpl for "
                  "NoiseEstimator.";
    return nullptr;
  }

  const float kMaxSmoothingHalflifeSecs = 0.7f;
  const float kUpdateTimeSecs = 1.f;
  const float kBoundHalfLifeSecs = 1.f;
  return absl::WrapUnique(new NoiseEstimator(
      num_samples_per_hop, std::round(kUpdateTimeSecs / kNumSecondsPerHop),
      num_features,
      std::pow(0.5f, kNumSecondsPerHop / kMaxSmoothingHalflifeSecs),
      std::pow(0.5f, kNumSecondsPerHop / kBoundHalfLifeSecs),
      std::move(log_mel_spectrogram_extractor)));
}

NoiseEstimator::NoiseEstimator(int num_samples_per_hop, int num_hops_per_update,
                               int num_features, float max_smoothing,
                               float bound_decay_factor,
                               std::unique_ptr<LogMelSpectrogramExtractorImpl>
                                   log_mel_spectrogram_extractor)
    : num_samples_per_hop_(num_samples_per_hop),
      num_hops_per_update_(num_hops_per_update),
      max_smoothing_(max_smoothing),
      bound_decay_factor_(bound_decay_factor),
      log_num_features_(std::log(static_cast<double>(num_features))),
      squared_smoothed_power_(num_features),
      tmp_min_smoothed_power_(num_features),
      noise_estimate_(num_features, 0.f),
      noise_bound_(num_features, 0.f),
      past_samples_hop_(num_samples_per_hop),
      is_noise_(true),
      num_hops_received_(0),
      next_sample_in_hop_(0),
      log_mel_spectrogram_extractor_(std::move(log_mel_spectrogram_extractor)) {
}

bool NoiseEstimator::ReceiveSamples(const absl::Span<const int16_t> samples) {
  if (samples.size() + next_sample_in_hop_ > num_samples_per_hop_) {
    LOG(ERROR) << "Buffer overflow in NoiseEstimator. Max sample"
               << " vector size is " << num_samples_per_hop_ << " but "
               << samples.size() << " were passed in and "
               << past_samples_hop_.size() << " were already in the buffer.";
    return false;
  }
  std::copy(samples.begin(), samples.end(),
            past_samples_hop_.begin() + next_sample_in_hop_);
  next_sample_in_hop_ += samples.size();
  // Extract a log mel spectrogram once the buffer is filled and pass it to the
  // noise estimator.
  if (next_sample_in_hop_ == num_samples_per_hop_) {
    next_sample_in_hop_ = 0;
    auto log_mel_spectrogram = log_mel_spectrogram_extractor_->Extract(
        absl::MakeConstSpan(past_samples_hop_));
    if (!log_mel_spectrogram.has_value()) {
      LOG(ERROR) << "Unable to extract features from decoded audio.";
      return false;
    }
    is_noise_ = ComputeIsNoise(log_mel_spectrogram.value());
    if (is_noise_) {
      DecayBounds();
    } else {
      UpdateNoiseEstimate(log_mel_spectrogram.value());
    }
  }
  return true;
}

void NoiseEstimator::UpdateNoiseEstimate(
    const std::vector<float>& current_power_db) {
  const size_t num_features = current_power_db.size();
  // Only executed once, the first time |num_samples_per_hop_| samples have been
  // passed to |ReceiveSamples|.
  if (smoothed_power_.empty()) {
    smoothed_power_ = current_power_db;
    for (size_t i = 0; i < num_features; ++i) {
      squared_smoothed_power_[i] = audio_dsp::Square(current_power_db[i]);
    }
    tmp_min_smoothed_power_ = current_power_db;
  }

  const float* cur_ptr = current_power_db.data();
  float* sm_ptr = smoothed_power_.data();
  float* sq_ptr = squared_smoothed_power_.data();
  float* ne_ptr = noise_estimate_.data();
  float* tmp_ptr = tmp_min_smoothed_power_.data();
  float* nb_ptr = noise_bound_.data();

  float sum_smoothed = 0.f;
  float sum_current = 0.f;
  for (size_t i = 0; i < num_features; ++i) {
    sum_smoothed += sm_ptr[i];
    sum_current += cur_ptr[i];
  }
  const float num_features_f = static_cast<float>(num_features);
  const float smoothing_correction = std::exp(-audio_dsp::Square(
      (sum_smoothed / num_features_f - sum_current / num_features_f) /
      kPowDiff));
  // Left-to-right float associativity matches
  // |max_smoothing_ * smoothing_correction * exp(...)|.
  const float smoothing_scale = max_smoothing_ * smoothing_correction;
  const double log_num_features = log_num_features_;

  // Fused single pass: compute per-bin smoothing factor, update smoothed and
  // squared-smoothed power, update minimum statistics, and recompute bounds
  // without allocating a temporary smoothing_factor vector or calling std::log
  // per bin.
  if (num_hops_received_ == 0) {
    for (size_t i = 0; i < num_features; ++i) {
      const float sm_old = sm_ptr[i];
      const float sf =
          smoothing_scale *
          std::exp(-audio_dsp::Square((sm_old - ne_ptr[i]) / kPowDiff));
      const float one_minus_sf = 1.f - sf;
      const float cur = cur_ptr[i];
      const float sm_new = sf * sm_old + one_minus_sf * cur;
      const float sq_new =
          sf * sq_ptr[i] + one_minus_sf * audio_dsp::Square(cur);
      sm_ptr[i] = sm_new;
      sq_ptr[i] = sq_new;

      ne_ptr[i] = std::min(tmp_ptr[i], sm_new);
      tmp_ptr[i] = sm_new;

      const float noise_variance =
          std::max<float>(0.f, sq_new - audio_dsp::Square(sm_new));
      nb_ptr[i] = kBoundFactor * std::sqrt(noise_variance * log_num_features);
    }
  } else {
    for (size_t i = 0; i < num_features; ++i) {
      const float sm_old = sm_ptr[i];
      const float sf =
          smoothing_scale *
          std::exp(-audio_dsp::Square((sm_old - ne_ptr[i]) / kPowDiff));
      const float one_minus_sf = 1.f - sf;
      const float cur = cur_ptr[i];
      const float sm_new = sf * sm_old + one_minus_sf * cur;
      const float sq_new =
          sf * sq_ptr[i] + one_minus_sf * audio_dsp::Square(cur);
      sm_ptr[i] = sm_new;
      sq_ptr[i] = sq_new;

      ne_ptr[i] = std::min(ne_ptr[i], sm_new);
      tmp_ptr[i] = std::min(tmp_ptr[i], sm_new);

      const float noise_variance =
          std::max<float>(0.f, sq_new - audio_dsp::Square(sm_new));
      nb_ptr[i] = kBoundFactor * std::sqrt(noise_variance * log_num_features);
    }
  }

  num_hops_received_ = (num_hops_received_ + 1) % num_hops_per_update_;
}

// The variance of non-smoothed noise is estimated and used to calculate the
// upper bound of the noise bound.
void NoiseEstimator::ComputeBounds() {
  const size_t num_features = smoothed_power_.size();
  const double log_num_features = log_num_features_;
  for (size_t i = 0; i < num_features; ++i) {
    float noise_variance =
        std::max<float>(0.f, squared_smoothed_power_[i] -
                                 audio_dsp::Square(smoothed_power_[i]));
    noise_bound_[i] =
        kBoundFactor * std::sqrt(noise_variance * log_num_features);
  }
}

bool NoiseEstimator::ComputeIsNoise(
    const std::vector<float>& current_power_db) {
  // Decide whether current hop is noise or not. A hop is considered to be
  // noise if it falls below |noise_estimate_| +- |noise_bound_|.
  for (int i = 0; i < current_power_db.size(); ++i) {
    if (std::abs(current_power_db.at(i) - noise_estimate_.at(i)) >
        noise_bound_.at(i)) {
      return false;
    }
  }
  return true;
}

void NoiseEstimator::DecayBounds() {
  // Exponentially decay |noise_bound_| if multiple hops in a row are noise.
  // This avoids getting stuck in the case where |noise_bound_| is very large,
  // as the decay eventually forces Update() to recalculate the bound.
  for (auto& element : noise_bound_) {
    // x(t) = x0 * (1/2) ^ (t / t_half_life)
    //      = x(t - 1) * (1/2) ^ (1 / t_half_life)
    element *= bound_decay_factor_;
  }
}

std::vector<float> NoiseEstimator::noise_estimate() const {
  return noise_estimate_;
}

bool NoiseEstimator::is_noise() const { return is_noise_; }

}  // namespace codec
}  // namespace chromemedia
