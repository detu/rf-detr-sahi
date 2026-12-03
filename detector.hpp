// Shared types: detections and image regions.
#pragma once

#include <opencv2/core.hpp>

struct Detection {
    cv::Rect2f box;  // (x, y, width, height)
    float confidence;
    int class_id;
};

struct Region {
    int x, y, width, height;
};
