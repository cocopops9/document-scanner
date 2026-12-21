// docs/tools/benchmark.cpp
//
// Measures detect() on random synthetic photos with exact ground truth. Every
// scene draws its own sheet size, format, pose, perspective, page content,
// background, distractors, shadow, illumination, noise and blur.
//
// Usage: benchmark SEED COUNT [CSV_FILE]
//
// The summary goes to the terminal; the CSV file holds one line per scene, so
// that two versions of the detector can be compared scene by scene with
// compare_benchmark.py. The scenes depend only on SEED and COUNT.

#include "document_detector.h"
#include "evaluation.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>

using cv::RNG;
using cv::Scalar;
using cv::Size;
using cv::Vec3f;

// Inclined sheet in the photo, corners in the order of the page corners.
// Returns an empty vector if the sheet does not fit inside the photo.
static std::vector<Point2f> randomSheet(RNG &rng, Size photo, double longSide, bool landscape)
{
    double cover = rng.uniform(0.15, 0.85); // sheet area over photo area, before perspective
    double w = std::sqrt(cover * photo.area() / longSide);
    double h = w * longSide;
    if (landscape)
        std::swap(w, h);

    double angle = rng.uniform(-25.0, 25.0) * CV_PI / 180;
    double cx = photo.width / 2.0 + rng.uniform(-30.0, 30.0);
    double cy = photo.height / 2.0 + rng.uniform(-30.0, 30.0);
    double tiltX = rng.uniform(-0.18, 0.18);
    double tiltY = rng.uniform(-0.12, 0.12);

    std::vector<Point2f> sheet;
    const int signs[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    for (auto &s : signs)
    {
        double depth = 1 + tiltX * s[0] + tiltY * s[1];
        double x = s[0] * w / 2 / depth, y = s[1] * h / 2 / depth;
        Point2f p(float(cx + x * std::cos(angle) - y * std::sin(angle)),
                  float(cy + x * std::sin(angle) + y * std::cos(angle)));
        if (p.x < 8 || p.y < 8 || p.x > photo.width - 9 || p.y > photo.height - 9)
            return {};
        sheet.push_back(p);
    }
    return sheet;
}

// Textured surface with up to three rectangular objects lying on it.
static Mat randomBackground(RNG &rng, Size photo, double level)
{
    Vec3f tint;
    for (int c = 0; c < 3; c++)
        tint[c] = rng.uniform(-15.f, 15.f);
    double grainA = rng.uniform(2.0, 14.0), grainB = rng.uniform(1.0, 8.0);
    double freqA = rng.uniform(0.01, 0.05), freqB = rng.uniform(0.03, 0.2);

    Mat bg(photo, CV_32FC3);
    for (int y = 0; y < photo.height; y++)
        for (int x = 0; x < photo.width; x++)
        {
            float g = float(level + grainA * std::sin(x * freqA + 3 * std::sin(y * 0.008)) +
                            grainB * std::sin(y * freqB + x * 0.004));
            bg.at<Vec3f>(y, x) = Vec3f(g, g, g) + tint;
        }

    int objects = rng.uniform(0, 4);
    for (int i = 0; i < objects; i++)
    {
        float x = rng.uniform(0.f, float(photo.width)), y = rng.uniform(0.f, float(photo.height));
        float w = rng.uniform(60.f, 200.f), h = rng.uniform(40.f, 140.f);
        Point2f corners[4];
        cv::RotatedRect(Point2f(x, y), cv::Size2f(w, h), rng.uniform(0.f, 180.f)).points(corners);
        std::vector<cv::Point> poly(corners, corners + 4);
        cv::fillConvexPoly(bg, poly, Scalar::all(rng.uniform(15.0, 240.0)));
    }
    return bg;
}

// Page with lines of words and, sometimes, a picture. One page in eight is blank.
static Mat randomPage(RNG &rng, double paper, double longSide, bool landscape)
{
    int shortPx = 1240, longPx = int(1240 * longSide);
    Mat page(landscape ? shortPx : longPx, landscape ? longPx : shortPx, CV_32FC3, Scalar::all(paper));
    if (rng.uniform(0, 8) != 0)
        for (int y = 120; y < page.rows - 120; y += 42)
        {
            if (rng.uniform(0, 9) == 0)
            {
                y += 40; // paragraph break
                continue;
            }
            int end = rng.uniform(0, 6) ? page.cols - 110 : page.cols / 2;
            for (int x = 110; x < end;)
            {
                int word = 30 + rng.uniform(0, 110);
                cv::rectangle(page, cv::Point(x, y), cv::Point(std::min(x + word, end), y + 18), Scalar::all(90), cv::FILLED);
                x += word + 18;
            }
        }
    if (rng.uniform(0, 3) == 0)
    {
        int y = rng.uniform(150, page.rows - 500);
        double v = rng.uniform(60.0, 200.0);
        cv::rectangle(page, cv::Point(110, y), cv::Point(page.cols / 2 + 100, y + 300), Scalar(v, 0.8 * v, 0.9 * v), cv::FILLED);
    }
    return page;
}

static Mat randomPhoto(RNG &rng, std::vector<Point2f> &gt)
{
    Size photo;
    double longSide = 0, level = 0, paper = 0;
    bool landscape = false;
    do
    {
        photo = rng.uniform(0, 4) == 0 ? Size(1000, 750) : Size(750, 1000);
        longSide = rng.uniform(0, 3) ? 1.414 : 1.294; // ISO A or US letter
        landscape = rng.uniform(0, 3) == 0;
        level = rng.uniform(20.0, 190.0);
        paper = rng.uniform(200.0, 245.0);
        gt = randomSheet(rng, photo, longSide, landscape);
    } while (gt.empty() || paper - level < 35);

    Mat background = randomBackground(rng, photo, level);
    Mat page = randomPage(rng, paper, longSide, landscape);

    std::vector<Point2f> flat = {{0, 0}, {float(page.cols - 1), 0}, {float(page.cols - 1), float(page.rows - 1)}, {0, float(page.rows - 1)}};
    Mat M = cv::getPerspectiveTransform(flat, gt);
    Mat sheet, mask;
    cv::warpPerspective(page, sheet, M, photo);
    cv::warpPerspective(Mat(page.size(), CV_32F, Scalar(1)), mask, M, photo);

    Mat shadow = Mat::zeros(photo, CV_32F);
    float shift = rng.uniform(0.f, 14.f);
    std::vector<cv::Point> outline;
    for (auto &p : gt)
        outline.emplace_back(int(p.x + shift), int(p.y + shift));
    cv::fillConvexPoly(shadow, outline, 1.0);
    cv::GaussianBlur(shadow, shadow, {0, 0}, rng.uniform(6.0, 18.0));
    float darkness = rng.uniform(0.f, 0.45f);

    float lightX = rng.uniform(0.f, float(photo.width)), lightY = rng.uniform(0.f, float(photo.height));
    float falloff = rng.uniform(0.f, 0.55f), diagonal = std::hypot(float(photo.width), float(photo.height));

    Mat img(photo, CV_32FC3);
    for (int y = 0; y < photo.height; y++)
        for (int x = 0; x < photo.width; x++)
        {
            float m = mask.at<float>(y, x);
            float light = 1.05f - falloff * std::hypot(x - lightX, y - lightY) / diagonal;
            Vec3f behind = background.at<Vec3f>(y, x) * (1 - darkness * shadow.at<float>(y, x));
            img.at<Vec3f>(y, x) = (sheet.at<Vec3f>(y, x) * m + behind * (1 - m)) * light;
        }

    Mat noise(photo, CV_32FC3);
    rng.fill(noise, RNG::NORMAL, 0, rng.uniform(2.0, 9.0));
    img += noise;
    cv::GaussianBlur(img, img, {0, 0}, rng.uniform(0.6, 1.6));
    Mat out;
    img.convertTo(out, CV_8UC3);
    return out;
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: benchmark SEED COUNT [CSV_FILE]\n";
        return 1;
    }
    RNG rng(std::stoull(argv[1]));
    int count = std::max(1, std::stoi(argv[2]));
    std::ofstream csv;
    if (argc > 3)
    {
        csv.open(argv[3]);
        csv << "scene,coverage,iou,ms\n";
    }

    std::vector<double> ious, times;
    for (int k = 0; k < count; k++)
    {
        std::vector<Point2f> gt;
        Mat photo = randomPhoto(rng, gt), img;
        double sc = 600.0 / std::max(photo.cols, photo.rows); // as in main.cpp
        cv::resize(photo, img, {}, sc, sc, cv::INTER_AREA);
        for (auto &p : gt)
            p *= float(sc);

        auto start = cv::getTickCount();
        std::vector<Point2f> quad = detect(img);
        double ms = 1000.0 * double(cv::getTickCount() - start) / cv::getTickFrequency();
        double iou = quad.size() == 4 ? IoU(quad, gt) : 0;
        ious.push_back(iou);
        times.push_back(ms);
        if (csv)
            csv << k << ',' << cv::contourArea(gt) / img.total() << ',' << iou << ',' << ms << '\n';
    }

    auto share = [&](double lo, double hi) {
        return 100.0 * double(std::count_if(ious.begin(), ious.end(), [&](double v) { return v >= lo && v < hi; })) / count;
    };
    double mean = std::accumulate(ious.begin(), ious.end(), 0.0) / count;
    std::sort(ious.begin(), ious.end());
    std::sort(times.begin(), times.end());
    std::printf("scenes %d  mean IoU %.4f  median %.4f\n", count, mean, ious[count / 2]);
    std::printf("IoU >= 0.95: %.1f %%   >= 0.90: %.1f %%   < 0.50: %.1f %%\n", share(0.95, 2), share(0.9, 2), share(-1, 0.5));
    std::printf("median time of detect(): %.1f ms\n", times[count / 2]);
    return 0;
}
