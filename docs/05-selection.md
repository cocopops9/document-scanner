# 05 · Selection, fallback and clipping

[Tour index](README.md) · previous: [04 Scoring](04-scoring.md) · next: [06 Evaluation and outputs](06-evaluation.md)

Chapter 04 gave every candidate a score. Three short steps turn that list into one answer.

```mermaid
flowchart LR
    A["scored candidates"] --> B{"best S >= 0.3 ?"}
    B -- yes --> D["best candidate"]
    B -- no --> C{"any contour ?"}
    C -- yes --> E["rectangle around the<br/>largest contour"]
    C -- no --> F["no document"]
    D --> G["clip to the image"]
    E --> G
```

## 5.1 Selection with a threshold

> **In the code** (`src/document_detector.cpp`, lines 93 to 102)
> ```cpp
> auto top = *std::max_element(list.begin(), list.end(), [](auto &a, auto &b) { return a.sc < b.sc; });
> if (top.sc >= 0.3) best = top.q;
> ```

The candidate with the highest score is accepted if $S \ge 0.3$. When several candidates share the maximum, `std::max_element` returns the first one in generation order (all Douglas-Peucker candidates come before all rectangles).

The threshold matters only for weak scenes. On `img_1` the winner scores 0.933 and even the weakest scored candidate reaches 0.446; on `img_2` two text blocks fall below 0.3, but the winner scores 0.892. Move the threshold in the [playground](playground/index.html) (group "Score") to see the fallback take over.

## 5.2 Fallback

> **In the code** (`src/document_detector.cpp`, lines 104 to 118)
> ```cpp
> if (C.empty()) return {};      // nothing to detect, for example in a uniform image
> auto &big = *std::max_element(C.begin(), C.end(), by |contourArea|);
> cv::RotatedRect rr = cv::minAreaRect(big);
> ```

If no candidate passes the gates, or the best score is below 0.3, the result is the minimum-area rectangle of the contour with the largest area. This is a guess, and the program does not mark it as such.

If the edge map contains no contour at all, for example in a uniform image, there is nothing to guess from: `detect()` returns an empty vector, and the program reports that no document was found ([6.3](06-evaluation.md#63-every-file-the-program-writes)).

## 5.3 Clipping

> **In the code** (`src/geometry_utils.cpp`, lines 44 to 48, called at the end of `detect()`)
> ```cpp
> p.x = std::clamp(p.x, 0.f, (float)(W - 1));
> p.y = std::clamp(p.y, 0.f, (float)(H - 1));
> ```

Rectangles from `minAreaRect` can extend beyond the image (a contour touching the border yields a rectangle partly outside). Each coordinate is clamped independently, which moves an outside corner to the nearest point of the image; the quadrilateral can therefore change shape slightly when it was partly outside.

The selected corners are otherwise returned as they are. Their precision is that of the contour: whole pixels of the working frame for a Douglas-Peucker candidate. An earlier version moved them by a further ±2 px in a "refinement" step, which has been removed because it rotated the result: [chapter 08](08-implementation-notes.md#2-the-refinement-rotated-the-result) has the analysis.

Continue with [06 Evaluation and outputs](06-evaluation.md).
