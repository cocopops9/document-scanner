// tests/test_document_scanner.cpp
//
// Unit tests without external frameworks: each CHECK prints the failing
// condition, and the program returns 1 if any of them failed.

#include "contour_analysis.h"
#include "document_detector.h"
#include "evaluation.h"
#include "file_io.h"
#include "geometry_utils.h"
#include <fstream>
#include <iostream>

static int failures = 0;

#define CHECK(cond)                                                          \
    do                                                                       \
    {                                                                        \
        if (!(cond))                                                         \
        {                                                                    \
            std::cerr << __func__ << ", line " << __LINE__ << ": " << #cond << "\n"; \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

// White sheet with perspective taper on a dark background, 450 x 600.
static const std::vector<Point2f> SHEET = {{110, 90}, {340, 90}, {390, 510}, {60, 510}};

static Mat renderSheet()
{
    Mat img(600, 450, CV_8UC3, cv::Scalar(50, 60, 70));
    std::vector<cv::Point> poly(SHEET.begin(), SHEET.end());
    cv::fillConvexPoly(img, poly, cv::Scalar(235, 235, 235), cv::LINE_AA);
    return img;
}

static void testEdgeSupport()
{
    Mat edges = Mat::zeros(600, 450, CV_8U);
    std::vector<cv::Point> poly(SHEET.begin(), SHEET.end());
    cv::polylines(edges, poly, true, 255);
    cv::dilate(edges, edges, Mat());

    std::vector<Point2f> shifted;
    for (auto &p : SHEET)
        shifted.push_back(p + Point2f(12, 12));

    CHECK(edgeSupport(SHEET, edges) > 0.99);
    CHECK(edgeSupport(shifted, edges) < 0.2);
    CHECK(edgeSupport(SHEET, Mat::zeros(600, 450, CV_8U)) == 0);
}

static void testDetectFollowsPerspective()
{
    // The enclosing rectangle of this sheet has IoU 0.85: only a candidate that
    // follows the tapered sides passes.
    auto quad = detect(renderSheet());
    CHECK(quad.size() == 4);
    CHECK(IoU(quad, SHEET) > 0.96);

    // The two horizontal sides must stay horizontal: no rotation is added.
    if (quad.size() == 4)
    {
        orderCCW(quad);
        CHECK(std::abs(quad[0].y - quad[1].y) <= 1);
        CHECK(std::abs(quad[2].y - quad[3].y) <= 1);
    }
}

static void testDetectUniformImage()
{
    CHECK(detect(Mat(600, 450, CV_8UC3, cv::Scalar(128, 128, 128))).empty());
}

static void testOrder()
{
    std::vector<Point2f> q = {SHEET[2], SHEET[0], SHEET[3], SHEET[1]};
    orderCCW(q);
    CHECK(q == SHEET); // clockwise on screen, from the top-most, left-most point
    CHECK(!crossSelf(q));
}

static void testIoU()
{
    std::vector<Point2f> a = {{0, 0}, {100, 0}, {100, 100}, {0, 100}};
    std::vector<Point2f> b = {{50, 0}, {150, 0}, {150, 100}, {50, 100}};
    CHECK(std::abs(IoU(a, a) - 1) < 1e-9);
    CHECK(std::abs(IoU(a, b) - 1.0 / 3) < 1e-6);
}

static void testGroundTruthFiles()
{
    fs::path dir = fs::temp_directory_path() / "document_scanner_tests";
    fs::create_directories(dir);

    std::ofstream(dir / "coordinates.txt") << "img_1: \"110 90\" \"340 90\" \"60 510\" \"390 510\"\n";
    CHECK(readGtFromCoordinatesFile(dir / "coordinates.txt", "img_1") == SHEET);
    CHECK(readGtFromCoordinatesFile(dir / "coordinates.txt", "photo").empty());

    std::ofstream(dir / "gt.txt") << "(110,90),(340,90),(390,510),(60,510)\n";
    CHECK(readGt(dir / "gt.txt") == SHEET);
    std::ofstream(dir / "gt.txt") << "nothing useful\n";
    CHECK(readGt(dir / "gt.txt").empty());

    saveTxt(dir / "pred.txt", {});
    CHECK(fs::exists(dir / "pred.txt") && fs::file_size(dir / "pred.txt") == 0);

    fs::remove_all(dir);
}

int main()
{
    testEdgeSupport();
    testDetectFollowsPerspective();
    testDetectUniformImage();
    testOrder();
    testIoU();
    testGroundTruthFiles();

    if (failures)
        std::cerr << failures << " check(s) failed\n";
    else
        std::cout << "All tests passed\n";
    return failures ? 1 : 0;
}
