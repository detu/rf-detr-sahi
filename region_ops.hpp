// RF-DETR region preprocessing and NMS-free decoding (CPU side).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// RF-DETR input: RGB, scaled to 0..1, then ImageNet mean/std.
// value = (pixel / 255 - mean[c]) / std[c], channel order R, G, B.
struct InputNorm {
    float mean[3] = {0.485f, 0.456f, 0.406f};
    float std[3] = {0.229f, 0.224f, 0.225f};
};

// How one image region maps onto the in_w x in_h network input. RF-DETR has
// no letterbox: the region is stretched to the full input (as LibreYOLO's
// preprocess_numpy and upstream RF-DETR predict() do), and the model's boxes
// are normalized to 0..1, so they map back with the region's own size.
struct RegionXform {
    int rx, ry, rw, rh;  // region in the image
};

// Write one region's network input (3 x in_h x in_w floats, planar RGB) from
// an 8-bit BGR image with rows `step` bytes apart. Resized like OpenCV's
// INTER_LINEAR on a float image (what LibreYOLO does: cv2.resize of the
// image / 255): each output pixel from the 2x2 source pixels around its
// half-pixel centre, no antialiasing, no rounding. Regions of the input size
// are copied 1:1.
inline void fill_region_input(const uint8_t* bgr, size_t step, const RegionXform& t, int in_w, int in_h,
                              const InputNorm& norm, float* dst) {
    const size_t plane = static_cast<size_t>(in_w) * in_h;
    // pixel (0..255) -> network value: pixel * scale[c] + bias[c]
    float scale[3], bias[3];
    for (int c = 0; c < 3; ++c) {
        scale[c] = 1.0f / (255.0f * norm.std[c]);
        bias[c] = -norm.mean[c] / norm.std[c];
    }
    // Network channel c (R, G, B) is BGR memory channel 2 - c

    if (t.rw == in_w && t.rh == in_h) {
        for (int y = 0; y < in_h; ++y) {
            const uint8_t* row = bgr + static_cast<size_t>(t.ry + y) * step + static_cast<size_t>(t.rx) * 3;
            for (int c = 0; c < 3; ++c) {
                float* out = dst + c * plane + static_cast<size_t>(y) * in_w;
                const int sc = 2 - c;
                const float s = scale[c], b = bias[c];
                for (int x = 0; x < in_w; ++x) out[x] = row[x * 3 + sc] * s + b;
            }
        }
        return;
    }

    std::vector<int> x0s(in_w), x1s(in_w);
    std::vector<float> fxs(in_w);
    // Source positions in double, as OpenCV computes them (float drifts on large inputs)
    const double sx = static_cast<double>(t.rw) / in_w, sy = static_cast<double>(t.rh) / in_h;
    for (int x = 0; x < in_w; ++x) {
        float u = static_cast<float>((x + 0.5) * sx - 0.5);
        u = u < 0.f ? 0.f : (u > t.rw - 1 ? static_cast<float>(t.rw - 1) : u);
        x0s[x] = static_cast<int>(u);
        x1s[x] = x0s[x] + 1 < t.rw ? x0s[x] + 1 : x0s[x];
        fxs[x] = u - x0s[x];
    }
    for (int y = 0; y < in_h; ++y) {
        float v = static_cast<float>((y + 0.5) * sy - 0.5);
        v = v < 0.f ? 0.f : (v > t.rh - 1 ? static_cast<float>(t.rh - 1) : v);
        const int y0 = static_cast<int>(v), y1 = y0 + 1 < t.rh ? y0 + 1 : y0;
        const float fy = v - y0;
        const uint8_t* r0 = bgr + static_cast<size_t>(t.ry + y0) * step + static_cast<size_t>(t.rx) * 3;
        const uint8_t* r1 = bgr + static_cast<size_t>(t.ry + y1) * step + static_cast<size_t>(t.rx) * 3;
        for (int c = 0; c < 3; ++c) {
            float* out = dst + c * plane + static_cast<size_t>(y) * in_w;
            const int sc = 2 - c;
            const float s = scale[c], b = bias[c];
            for (int x = 0; x < in_w; ++x) {
                const int a = x0s[x] * 3 + sc, bb = x1s[x] * 3 + sc;
                const float fx = fxs[x];
                const float top = r0[a] + (static_cast<float>(r0[bb]) - r0[a]) * fx;
                const float bot = r1[a] + (static_cast<float>(r1[bb]) - r1[a]) * fx;
                out[x] = (top + (bot - top) * fy) * s + b;
            }
        }
    }
}

// COCO category ids (1..90, 11 unused) in order: position = contiguous
// 80-class index. RF-DETR COCO checkpoints have a 91-wide head whose column
// index is the COCO category id; LibreYOLO maps those to the 80 YOLO classes.
inline const std::vector<int>& coco91_to_coco80() {
    static const std::vector<int> table = [] {
        static const int ids[80] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 14, 15, 16, 17,
                                    18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
                                    37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
                                    54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73,
                                    74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90};
        std::vector<int> t(91, -1);
        for (int i = 0; i < 80; ++i) t[ids[i]] = i;
        return t;
    }();
    return table;
}

// One detection in region pixels.
struct Candidate {
    float score;
    float x1, y1, x2, y2;
    int cls;
};

// RF-DETR's NMS-free selection, as LibreYOLO's _parse_rfdetr does it:
// sigmoid of the class logits, the top max_det scores over all query x class
// pairs (one query can give boxes of several classes), kept if score > conf,
// then (coco91) COCO category ids mapped to the 80 classes, dropping the
// unused ids. No NMS: each query predicts one object.
//
// boxes: Q x 4 (cx, cy, w, h, normalized to 0..1), logits: Q x C. Boxes are
// scaled to the region (rw x rh pixels) and clamped to it. cands gets the
// selected boxes, highest score first.
inline void decode_rfdetr(const float* boxes, const float* logits, int Q, int C, int rw, int rh, float conf,
                          int max_det, bool coco91, std::vector<Candidate>& cands) {
    struct Hit {
        float logit;
        int idx;  // q * C + c
    };
    if (conf >= 1.0f) return;
    // sigmoid(x) > conf  <=>  x > logit(conf): compare logits, no exp per score.
    // Filtering by conf before the top-K gives the same set as LibreYOLO's
    // topk-then-threshold, without sorting all Q * C scores.
    const bool all = conf <= 0.0f;
    const float thr = all ? 0.0f : std::log(conf / (1.0f - conf));
    std::vector<Hit> hits;
    const int n = Q * C;
    for (int i = 0; i < n; ++i)
        if (all || logits[i] > thr) hits.push_back({logits[i], i});
    const size_t k = std::min(hits.size(), static_cast<size_t>(std::max(max_det, 0)));
    std::partial_sort(hits.begin(), hits.begin() + k, hits.end(), [](const Hit& a, const Hit& b) {
        return a.logit != b.logit ? a.logit > b.logit : a.idx < b.idx;
    });

    const std::vector<int>& map91 = coco91_to_coco80();
    const float fw = static_cast<float>(rw), fh = static_cast<float>(rh);
    auto clampf = [](float v, float hi) { return v < 0.f ? 0.f : (v > hi ? hi : v); };
    cands.reserve(cands.size() + k);
    for (size_t i = 0; i < k; ++i) {
        const int q = hits[i].idx / C;
        int cls = hits[i].idx % C;
        if (coco91) {
            cls = cls < static_cast<int>(map91.size()) ? map91[cls] : -1;
            if (cls < 0) continue;  // unused COCO id (0, 12, 26, ...)
        }
        const float* b = boxes + static_cast<size_t>(q) * 4;
        const float hw = 0.5f * b[2], hh = 0.5f * b[3];
        const float x1 = clampf((b[0] - hw) * fw, fw), y1 = clampf((b[1] - hh) * fh, fh);
        const float x2 = clampf((b[0] + hw) * fw, fw), y2 = clampf((b[1] + hh) * fh, fh);
        const float score = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(hits[i].logit))));
        cands.push_back({score, x1, y1, x2, y2, cls});
    }
}
