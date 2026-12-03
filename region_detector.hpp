// Detector on top of an inference engine (runner.hpp): resizes the regions of
// an image to the model input, runs them in batches, picks RF-DETR's NMS-free
// detections and maps the boxes back to the image.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "detector.hpp"
#include "runner.hpp"

struct DetectorInfo {
    std::string backend;  // what actually runs, e.g. "CUDA"
    std::string in_name, boxes_name, logits_name;
    int batch = 1;
    int in_w = 0, in_h = 0;
    int queries = 0, classes = 0;
};

class RegionDetector {
public:
    // Opens the model and checks it on a blank input. Returns null and sets
    // error on failure.
    static std::unique_ptr<RegionDetector> create(const EngineConfig& cfg, DetectorInfo& info, std::string& error);

    // Run the model on every region (stretched to the input size). per_region[i]
    // gets region i's detections in image coordinates: the top max_det
    // query x class scores above conf, no NMS (RF-DETR predicts one box per
    // object). coco91: map COCO category ids (91-wide head) to the 80 classes.
    // Returns the number of regions that failed.
    int detect(const cv::Mat& bgr, const std::vector<Region>& regions, float conf, int max_det, bool coco91,
               std::vector<std::vector<Detection>>& per_region);

    std::string last_run_desc() const { return last_; }

private:
    RegionDetector() = default;
    std::unique_ptr<Runner> runner_;
    DetectorInfo info_;
    std::string last_;
};
