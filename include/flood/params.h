// Algorithm constants shared by the CPU reference and the CUDA kernels.
// These are the values of the original (audited) implementation; they were NOT
// tuned or changed during the upgrade so that legacy results stay comparable.
#pragma once

namespace flood {

// Candidate-water colour rule in HSV space (H in degrees [0,360), S in [0,1],
// V in [0,255]). A pixel is a candidate if all four conditions hold.
constexpr float kHueMinDeg = 170.0f;
constexpr float kHueMaxDeg = 260.0f;
constexpr float kSaturationMin = 0.12f;
constexpr float kValueMin = 25.0f;

// Highlight = alpha blend with pure red: out = orig*kOriginalWeight + red*kHighlightWeight
constexpr float kOriginalWeight = 0.55f;
constexpr float kHighlightWeight = 0.45f;
// Contribution of the pure-red overlay to the red channel (255 * 0.45).
// Defined once so CPU and GPU evaluate the identical float expression.
constexpr float kRedBoost = 255.0f * kHighlightWeight;

// Largest block edge supported by the shared-memory morphology kernel (its
// static tile is (kMaxBlockDim+2)^2 bytes) and the hardware limit on threads
// per block for all current NVIDIA GPUs.
constexpr int kMaxBlockDim = 64;
constexpr int kMaxThreadsPerBlock = 1024;

}  // namespace flood
