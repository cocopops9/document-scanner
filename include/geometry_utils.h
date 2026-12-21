// include/geometry_utils.h
#ifndef GEOMETRY_UTILS_H_
#define GEOMETRY_UTILS_H_

#include <opencv2/opencv.hpp>
#include <vector>

using cv::Mat;
using cv::Point;
using cv::Point2f;

/**
 * Utility functions for geometric operations.
 */

/**
 * Sorts four points by angle around their centre, starting from the top-most
 * one. The order is clockwise on screen, because the y axis points down.
 */
void orderCCW(std::vector<Point2f> &q);

/**
 * Checks if a quadrilateral is self-intersecting.
 */
bool crossSelf(const std::vector<Point2f> &q);

/**
 * Clips a point to be within image boundaries.
 */
void clipPt(Point2f &p, int W, int H);

#endif // GEOMETRY_UTILS_H_