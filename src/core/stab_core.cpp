// Port of prototype/stabilize.py (v3: background-first, half-res tracking).
#include "stab_core.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <sstream>

namespace fs {

// ---------------------------------------------------------------------------
// Similarity helpers

cv::Matx33d toMatrix(const Sim& p) {
    const double s = std::exp(p.ls);
    const double c = s * std::cos(p.a), sn = s * std::sin(p.a);
    return {c, -sn, p.tx, sn, c, p.ty, 0, 0, 1};
}

Sim toParams(const cv::Matx33d& m) {
    Sim p;
    p.tx = m(0, 2);
    p.ty = m(1, 2);
    p.a = std::atan2(m(1, 0), m(0, 0));
    p.ls = std::log(std::hypot(m(0, 0), m(1, 0)));
    return p;
}

static cv::Matx33d affine3(const cv::Mat& m23) {
    return {m23.at<double>(0, 0), m23.at<double>(0, 1), m23.at<double>(0, 2),
            m23.at<double>(1, 0), m23.at<double>(1, 1), m23.at<double>(1, 2),
            0, 0, 1};
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ---------------------------------------------------------------------------
// Grayscale conversion

cv::Mat toGray8(const cv::Mat& img4) {
    CV_Assert(img4.channels() == 4);
    cv::Mat f;
    double scale = 1.0;
    switch (img4.depth()) {
        case CV_8U: scale = 1.0; break;
        case CV_16U: scale = 255.0 / 65535.0; break;
        case CV_32F: scale = 255.0; break;
        default: CV_Error(cv::Error::StsUnsupportedFormat, "unsupported depth");
    }
    img4.convertTo(f, CV_32F, scale);
    std::vector<cv::Mat> ch;
    cv::split(f, ch);
    cv::Mat g = (ch[0] + 2 * ch[1] + ch[2]) * 0.25;
    cv::Mat out;
    g.convertTo(out, CV_8U);  // saturates
    return out;
}

// ---------------------------------------------------------------------------
// Tracking

namespace {

constexpr int GX = 8, GY = 6;  // feature buckets across the picture

std::vector<cv::Point2f> gridFeatures(const cv::Mat& img, const cv::Rect& r, int perCell = 12) {
    std::vector<cv::Point2f> out;
    for (int j = 0; j < GY; ++j) {
        for (int i = 0; i < GX; ++i) {
            const int cx0 = r.x + r.width * i / GX, cx1 = r.x + r.width * (i + 1) / GX;
            const int cy0 = r.y + r.height * j / GY, cy1 = r.y + r.height * (j + 1) / GY;
            if (cx1 - cx0 < 8 || cy1 - cy0 < 8) continue;
            std::vector<cv::Point2f> p;
            cv::goodFeaturesToTrack(img(cv::Rect(cx0, cy0, cx1 - cx0, cy1 - cy0)), p, perCell,
                                    0.02, 8, cv::noArray(), 7);
            for (auto& q : p) out.emplace_back(q.x + cx0, q.y + cy0);
        }
    }
    return out;
}

int cellOf(const cv::Point2f& p, const cv::Rect& r) {
    int i = std::clamp((int)((p.x - r.x) * GX / r.width), 0, GX - 1);
    int j = std::clamp((int)((p.y - r.y) * GY / r.height), 0, GY - 1);
    return j * GX + i;
}

struct Estimate {
    cv::Matx33d m;  // tracking-res px, centre-relative
    int inliers = 0;
    int cells = 0;
};

// Candidate motions between two frames: up to three by sequential RANSAC
// (the scene, and e.g. a person close to the lens). Which one is the camera
// is decided later, jointly over time (Analyzer::finish).
std::vector<Estimate> candidateMotions(const cv::Mat& prev, const cv::Mat& cur,
                                       const cv::Rect& rect, const cv::Point2f& center) {
    std::vector<Estimate> res;
    auto pts = gridFeatures(prev, rect);
    if (pts.size() < 12) return res;

    const cv::Size win(25, 25);
    const cv::TermCriteria crit(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
    std::vector<cv::Point2f> nxt, back;
    std::vector<uchar> st, st2;
    std::vector<float> err;
    cv::calcOpticalFlowPyrLK(prev, cur, pts, nxt, st, err, win, 4, crit);
    cv::calcOpticalFlowPyrLK(cur, prev, nxt, back, st2, err, win, 4, crit);

    std::vector<cv::Point2f> a, b;
    std::vector<int> cells;
    for (size_t k = 0; k < pts.size(); ++k) {
        const double fb = cv::norm(pts[k] - back[k]);
        if (st[k] && st2[k] && fb < 0.7) {
            a.push_back(pts[k] - center);
            b.push_back(nxt[k] - center);
            cells.push_back(cellOf(pts[k], rect));
        }
    }
    std::vector<char> remaining(a.size(), 1);
    for (int model = 0; model < 3; ++model) {
        std::vector<int> idx;
        for (size_t k = 0; k < a.size(); ++k)
            if (remaining[k]) idx.push_back((int)k);
        if (idx.size() < 12) break;
        std::vector<cv::Point2f> ai, bi;
        for (int k : idx) {
            ai.push_back(a[k]);
            bi.push_back(b[k]);
        }
        std::vector<uchar> inl;
        cv::Mat m = cv::estimateAffinePartial2D(ai, bi, inl, cv::RANSAC, 1.5, 3000, 0.999, 10);
        if (m.empty()) break;
        std::vector<int> sel;
        for (size_t k = 0; k < idx.size(); ++k)
            if (inl[k]) sel.push_back(idx[k]);
        if (sel.size() < 10) break;
        std::vector<char> seen(GX * GY, 0);
        int cover = 0;
        for (int k : sel) {
            remaining[k] = 0;
            if (!seen[cells[k]]) {
                seen[cells[k]] = 1;
                ++cover;
            }
        }
        res.push_back({affine3(m), (int)sel.size(), cover});
    }
    return res;
}

// Global translation by phase correlation of gradients (blur tolerant).
bool phaseShift(const cv::Mat& prev, const cv::Mat& cur, const cv::Rect& r, cv::Point2d& shift) {
    cv::Mat a, b;
    prev(r).convertTo(a, CV_32F);
    cur(r).convertTo(b, CV_32F);
    cv::GaussianBlur(a, a, cv::Size(5, 5), 0);
    cv::GaussianBlur(b, b, cv::Size(5, 5), 0);
    cv::Laplacian(a, a, CV_32F);
    cv::Laplacian(b, b, CV_32F);
    cv::Mat win;
    cv::createHanningWindow(win, a.size(), CV_32F);
    double resp = 0;
    shift = cv::phaseCorrelate(a, b, win, &resp);
    return resp > 0.08;
}

}  // namespace

// ---------------------------------------------------------------------------
// Analyzer

Analyzer::Analyzer(int width, int height, double fps, AnalyzerParams p)
    : p_(p), w_(width), h_(height), fps_(fps) {
    clahe_ = cv::createCLAHE(2.5, cv::Size(8, 8));
}

void Analyzer::addApertureSample(const cv::Mat& gray8) {
    if (gray8.empty()) return;
    CV_Assert(gray8.type() == CV_8UC1 && gray8.cols == w_ && gray8.rows == h_);
    if (gmax_.empty())
        gmax_ = gray8.clone();
    else
        cv::max(gmax_, gray8, gmax_);
}

// Bounding box of the area that is ever bright (the projected picture):
// columns/rows whose 90th percentile of the max image exceeds the threshold.
void Analyzer::prepareGeometry() {
    int x0 = 0, x1 = w_, y0 = 0, y1 = h_;
    if (!gmax_.empty()) {
        auto pct90 = [](std::vector<uchar> v) {
            // numpy percentile, linear interpolation
            std::sort(v.begin(), v.end());
            const double pos = 0.9 * (v.size() - 1);
            const size_t lo = (size_t)pos;
            const size_t hi = std::min(lo + 1, v.size() - 1);
            return v[lo] + (pos - lo) * (v[hi] - v[lo]);
        };
        std::vector<int> cols, rows;
        for (int x = 0; x < w_; ++x) {
            std::vector<uchar> c(h_);
            for (int y = 0; y < h_; ++y) c[y] = gmax_.at<uchar>(y, x);
            if (pct90(c) > p_.apertureThreshold) cols.push_back(x);
        }
        for (int y = 0; y < h_; ++y) {
            const uchar* r = gmax_.ptr<uchar>(y);
            std::vector<uchar> c(r, r + w_);
            if (pct90(c) > p_.apertureThreshold) rows.push_back(y);
        }
        // fall back to the full frame for very dark material
        if (cols.size() > (size_t)w_ / 4 && rows.size() > (size_t)h_ / 4) {
            x0 = cols.front();
            x1 = cols.back() + 1;
            y0 = rows.front();
            y1 = rows.back() + 1;
        }
    }
    aperture_ = cv::Rect(x0, y0, x1 - x0, y1 - y0);
    const int mx = (int)(aperture_.width * p_.inset), my = (int)(aperture_.height * p_.inset);
    inner_ = cv::Rect(x0 + mx, y0 + my, aperture_.width - 2 * mx, aperture_.height - 2 * my);
    const double s = p_.trackScale;
    innerT_ = cv::Rect((int)(inner_.x * s), (int)(inner_.y * s), 0, 0);
    innerT_.width = (int)(inner_.br().x * s) - innerT_.x;
    innerT_.height = (int)(inner_.br().y * s) - innerT_.y;
    centerT_ = cv::Point2f((float)((x0 + x1) / 2.0 * s), (float)((y0 + y1) / 2.0 * s));
    geomReady_ = true;
}

void Analyzer::addFrame(const cv::Mat& gray8) {
    if (!geomReady_) prepareGeometry();
    Rec rec;
    if (gray8.empty()) {
        rec.missing = true;
        recs_.push_back(rec);
        havePrev_ = false;
        return;
    }
    CV_Assert(gray8.type() == CV_8UC1 && gray8.cols == w_ && gray8.rows == h_);

    // local contrast boost finds detail in shadows; area downscaling
    // suppresses grain/dust so the tracker locks onto real scene structure
    cv::Mat eq, curT, thumb;
    clahe_->apply(gray8, eq);
    cv::resize(eq, curT, cv::Size(), p_.trackScale, p_.trackScale, cv::INTER_AREA);
    cv::resize(gray8(inner_), thumb, cv::Size(96, 72), 0, 0, cv::INTER_LINEAR);
    thumb.convertTo(thumb, CV_32F);

    if (havePrev_) {
        cv::Mat diff;
        cv::absdiff(thumb, prevThumb_, diff);
        rec.mad = cv::mean(diff)[0];

        for (const Estimate& e : candidateMotions(prevT_, curT, innerT_, centerT_)) {
            rec.maxInliers = std::max(rec.maxInliers, e.inliers);
            if (e.inliers < p_.minInliers || e.cells < p_.minCells) continue;
            cv::Matx33d m = e.m;
            m(0, 2) /= p_.trackScale;
            m(1, 2) /= p_.trackScale;
            rec.cands.push_back({toParams(m), e.inliers, e.cells});
        }
        if (rec.cands.empty()) {
            cv::Point2d sh;
            if (phaseShift(prevT_, curT, innerT_, sh)) {
                rec.hasPhase = true;
                rec.phase.tx = sh.x / p_.trackScale;
                rec.phase.ty = sh.y / p_.trackScale;
            }
        }
    } else if (!recs_.empty()) {
        rec.missing = true;  // previous frame was unavailable
    }
    recs_.push_back(rec);
    prevT_ = curT;
    prevThumb_ = thumb;
    havePrev_ = true;
}

Analysis Analyzer::finish() {
    if (!geomReady_) prepareGeometry();
    Analysis an;
    an.width = w_;
    an.height = h_;
    an.fps = fps_;
    an.aperture = aperture_;
    const int n = (int)recs_.size();
    an.steps.assign(n, Sim{});
    an.source.assign(n, Source::Start);
    an.cuts = {0};
    std::vector<char> known(n, 1);

    // 1. splices: a big picture change that tracking can't follow
    for (int i = 1; i < n; ++i) {
        const Rec& r = recs_[i];
        if (r.missing) continue;
        std::vector<double> win;
        for (int k = std::max(1, i - 9); k < std::min(n, i + 10); ++k)
            if (!recs_[k].missing) win.push_back(recs_[k].mad);
        const double local = median(win);
        if (r.mad > std::max(p_.cutMadMin, p_.cutMad * local) && r.maxInliers < 8) {
            an.cuts.push_back(i);
            an.source[i] = Source::Cut;
        }
    }

    // 2. per scene, choose one candidate motion per frame (Viterbi): reward
    // picture coverage, penalise abrupt changes from the neighbouring frames'
    // chosen motion. A person moving through the frame is a brief, abrupt
    // detour from the camera's path, so the scene's motion wins over time.
    const double tScale = p_.motionScale * aperture_.width;
    const double aScale = p_.motionAngle * CV_PI / 180.0;
    auto change = [&](const Sim& p, const Sim& q) {
        const double c = std::hypot(p.tx - q.tx, p.ty - q.ty) / tScale + std::abs(p.a - q.a) / aScale;
        return p_.wMotion * std::min(c, p_.motionCap);
    };
    std::vector<int> bounds = an.cuts;
    bounds.push_back(n);
    std::vector<int> choice(n, -1);
    for (size_t s = 0; s + 1 < bounds.size(); ++s) {
        // runs of consecutive frames that have candidates
        int i = bounds[s] + 1;
        const int end = bounds[s + 1];
        while (i < end) {
            if (recs_[i].missing || recs_[i].cands.empty()) {
                ++i;
                continue;
            }
            int j = i;
            while (j < end && !recs_[j].missing && !recs_[j].cands.empty()) ++j;
            // DP over frames i..j-1
            std::vector<std::vector<double>> cost(j - i);
            std::vector<std::vector<int>> from(j - i);
            for (int f = i; f < j; ++f) {
                const auto& cs = recs_[f].cands;
                auto& c = cost[f - i];
                auto& b = from[f - i];
                c.assign(cs.size(), 0.0);
                b.assign(cs.size(), -1);
                for (size_t k = 0; k < cs.size(); ++k) {
                    double best = 0;
                    if (f > i) {
                        const auto& prevCs = recs_[f - 1].cands;
                        const auto& pc = cost[f - 1 - i];
                        best = 1e300;
                        for (size_t q = 0; q < prevCs.size(); ++q) {
                            const double v = pc[q] + change(cs[k].m, prevCs[q].m);
                            if (v < best) {
                                best = v;
                                b[k] = (int)q;
                            }
                        }
                    }
                    c[k] = best - p_.wCover * cs[k].cells;
                }
            }
            int k = (int)(std::min_element(cost.back().begin(), cost.back().end()) - cost.back().begin());
            for (int f = j - 1; f >= i; --f) {
                choice[f] = k;
                k = from[f - i][k];
            }
            i = j;
        }
    }

    // 3. steps: chosen motion, else phase-correlation shift, else unknown
    for (int i = 1; i < n; ++i) {
        const Rec& r = recs_[i];
        if (an.source[i] == Source::Cut) continue;
        if (r.missing) {
            known[i] = 0;
            an.source[i] = Source::Interp;
        } else if (choice[i] >= 0) {
            an.steps[i] = r.cands[choice[i]].m;
            an.source[i] = Source::Track;
        } else if (r.hasPhase) {
            an.steps[i] = r.phase;
            an.source[i] = Source::Phase;
        } else {
            known[i] = 0;
            an.source[i] = Source::Interp;
        }
    }

    // Fill unknown steps with the mean of the two nearest known steps in the
    // same segment (constant-velocity guess beats "no motion").
    auto segOf = [&](int i) {
        return (int)(std::upper_bound(an.cuts.begin(), an.cuts.end(), i) - an.cuts.begin());
    };
    auto isCut = [&](int j) { return std::binary_search(an.cuts.begin(), an.cuts.end(), j); };
    std::vector<Sim> filled = an.steps;
    for (int i = 0; i < n; ++i) {
        if (known[i]) continue;
        const int seg = segOf(i);
        std::vector<std::pair<int, int>> cands;
        for (int j = 0; j < n; ++j)
            if (j != i && known[j] && !isCut(j) && segOf(j) == seg)
                cands.push_back({std::abs(j - i), j});
        std::sort(cands.begin(), cands.end());
        Sim m;
        const int take = (int)std::min<size_t>(2, cands.size());
        for (int k = 0; k < take; ++k) {
            const Sim& s = an.steps[cands[k].second];
            m.tx += s.tx / take;
            m.ty += s.ty / take;
            m.a += s.a / take;
            m.ls += s.ls / take;
        }
        filled[i] = m;
    }
    an.steps = filled;
    return an;
}

// ---------------------------------------------------------------------------
// Serialization (stored in a hidden string parameter in the Vegas project)

std::string Analysis::serialize() const {
    std::ostringstream o;
    o.precision(10);
    o << "FSA1 " << width << ' ' << height << ' ' << fps << ' ' << startTime << ' '
      << aperture.x << ' ' << aperture.y << ' ' << aperture.width << ' ' << aperture.height
      << ' ' << steps.size() << '\n';
    o << "cuts";
    for (int c : cuts) o << ' ' << c;
    o << '\n';
    char buf[128];
    for (size_t i = 0; i < steps.size(); ++i) {
        const Sim& s = steps[i];
        std::snprintf(buf, sizeof buf, "%.3f %.3f %.7f %.7f %d\n", s.tx, s.ty, s.a, s.ls,
                      (int)source[i]);
        o << buf;
    }
    return o.str();
}

bool Analysis::deserialize(const std::string& s, Analysis& out) {
    std::istringstream in(s);
    std::string tag;
    size_t n = 0;
    Analysis a;
    if (!(in >> tag) || tag != "FSA1") return false;
    if (!(in >> a.width >> a.height >> a.fps >> a.startTime >> a.aperture.x >> a.aperture.y >>
          a.aperture.width >> a.aperture.height >> n))
        return false;
    if (!(in >> tag) || tag != "cuts") return false;
    a.cuts.clear();
    std::string line;
    std::getline(in, line);
    std::istringstream cl(line);
    int c;
    while (cl >> c) a.cuts.push_back(c);
    if (a.cuts.empty() || a.cuts[0] != 0) return false;
    a.steps.resize(n);
    a.source.resize(n);
    for (size_t i = 0; i < n; ++i) {
        int src;
        if (!(in >> a.steps[i].tx >> a.steps[i].ty >> a.steps[i].a >> a.steps[i].ls >> src))
            return false;
        a.source[i] = (Source)src;
    }
    out = std::move(a);
    return out.valid();
}

std::string Analysis::summary() const {
    int tracked = 0, est = 0;
    for (auto s : source) {
        if (s == Source::Track) ++tracked;
        if (s == Source::Phase || s == Source::Interp) ++est;
    }
    std::ostringstream o;
    o << frames() << " frames, " << cuts.size() << (cuts.size() == 1 ? " scene" : " scenes")
      << ", " << tracked << " tracked";
    if (est) o << ", " << est << " estimated";
    return o.str();
}

// ---------------------------------------------------------------------------
// Path smoothing

std::vector<Sim> gaussianSmooth(const std::vector<Sim>& x, double sigma) {
    const int n = (int)x.size();
    if (sigma <= 0 || n < 3) return x;
    const int r = (int)(3 * sigma);
    std::vector<double> k(2 * r + 1);
    double sum = 0;
    for (int i = -r; i <= r; ++i) sum += k[i + r] = std::exp(-0.5 * (i / sigma) * (i / sigma));
    for (double& v : k) v /= sum;
    // numpy pad: "reflect" (mirror without repeating the edge) if n > r, else "edge"
    const bool reflect = n > r;
    auto at = [&](int i) -> const Sim& {
        if (i < 0) return x[reflect ? -i : 0];
        if (i >= n) return x[reflect ? 2 * (n - 1) - i : n - 1];
        return x[i];
    };
    std::vector<Sim> out(n);
    for (int i = 0; i < n; ++i) {
        Sim s;
        for (int j = -r; j <= r; ++j) {
            const Sim& v = at(i + j);
            const double w = k[j + r];
            s.tx += w * v.tx;
            s.ty += w * v.ty;
            s.a += w * v.a;
            s.ls += w * v.ls;
        }
        out[i] = s;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Corridor smoothing: projected Newton (Bertsekas 1982) on
//   f(x) = 1/2 x'Hx - b'x,  lo <= x <= hi,  H = 2(D2'D2 + w0 I), b = 2 w0 p
// H is pentadiagonal; Newton steps on the free frames use a banded Cholesky.

namespace {

struct Penta {
    std::vector<double> d0, d1, d2;  // diagonal, 1st and 2nd off-diagonals
    explicit Penta(int n, double w0) : d0(n, 12.0), d1(n - 1, -8.0), d2(n - 2, 2.0) {
        d0[0] = d0[n - 1] = 2.0;
        d0[1] = d0[n - 2] = 10.0;
        d1[0] = d1[n - 2] = -4.0;
        for (double& v : d0) v += 2 * w0;
    }
    void mul(const std::vector<double>& x, std::vector<double>& y) const {
        const int n = (int)x.size();
        for (int i = 0; i < n; ++i) {
            double v = d0[i] * x[i];
            if (i + 1 < n) v += d1[i] * x[i + 1];
            if (i >= 1) v += d1[i - 1] * x[i - 1];
            if (i + 2 < n) v += d2[i] * x[i + 2];
            if (i >= 2) v += d2[i - 2] * x[i - 2];
            y[i] = v;
        }
    }
    // H(i, j) for |i - j| <= 2
    double at(int i, int j) const {
        if (i > j) std::swap(i, j);
        const int g = j - i;
        return g == 0 ? d0[i] : g == 1 ? d1[i] : g == 2 ? d2[i] : 0.0;
    }
};

// Solve H_FF x = rhs for the free index set fi (sorted). The submatrix of a
// pentadiagonal matrix on any index subset is again pentadiagonal in the
// reduced ordering. Banded Cholesky, O(m).
void solveFree(const Penta& H, const std::vector<int>& fi, std::vector<double>& rhs) {
    const int m = (int)fi.size();
    std::vector<double> L0(m), L1(m, 0.0), L2(m, 0.0);  // L(i,i), L(i,i-1), L(i,i-2)
    for (int i = 0; i < m; ++i) {
        if (i >= 2) L2[i] = H.at(fi[i], fi[i - 2]) / L0[i - 2];
        if (i >= 1) {
            double a = H.at(fi[i], fi[i - 1]);
            if (i >= 2) a -= L2[i] * L1[i - 1];
            L1[i] = a / L0[i - 1];
        }
        const double d = H.at(fi[i], fi[i]) - L1[i] * L1[i] - L2[i] * L2[i];
        L0[i] = std::sqrt(std::max(d, 1e-300));
    }
    for (int i = 0; i < m; ++i) {
        double v = rhs[i];
        if (i >= 1) v -= L1[i] * rhs[i - 1];
        if (i >= 2) v -= L2[i] * rhs[i - 2];
        rhs[i] = v / L0[i];
    }
    for (int i = m - 1; i >= 0; --i) {
        double v = rhs[i];
        if (i + 1 < m) v -= L1[i + 1] * rhs[i + 1];
        if (i + 2 < m) v -= L2[i + 2] * rhs[i + 2];
        rhs[i] = v / L0[i];
    }
}

int corridorColumn(const std::vector<double>& p, double r, double tau, std::vector<double>& x) {
    const int n = (int)p.size();
    const double w0 = std::pow(tau, -4.0);
    const Penta H(n, w0);
    std::vector<double> lo(n), hi(n), b(n), g(n), d(n), xn(n), tmp(n);
    double scale = 1.0;
    for (int i = 0; i < n; ++i) {
        lo[i] = p[i] - r;
        hi[i] = p[i] + r;
        b[i] = 2 * w0 * p[i];
        scale = std::max(scale, std::abs(b[i]));
        x[i] = std::clamp(x[i], lo[i], hi[i]);
    }
    auto f = [&](const std::vector<double>& v) {
        H.mul(v, tmp);
        double s = 0;
        for (int i = 0; i < n; ++i) s += 0.5 * v[i] * tmp[i] - b[i] * v[i];
        return s;
    };
    int it = 0;
    for (; it < 200; ++it) {
        H.mul(x, g);
        double pgMax = 0;
        for (int i = 0; i < n; ++i) {
            g[i] -= b[i];
            pgMax = std::max(pgMax, std::abs(x[i] - std::clamp(x[i] - g[i], lo[i], hi[i])));
        }
        if (pgMax < 1e-7 * scale) break;
        const double eps = std::min(1e-3 * r, pgMax);
        std::vector<int> fi;
        std::vector<double> rhs;
        for (int i = 0; i < n; ++i) {
            const bool bind = (x[i] <= lo[i] + eps && g[i] > 0) || (x[i] >= hi[i] - eps && g[i] < 0);
            if (bind) {
                d[i] = -g[i] / H.d0[i];
            } else {
                fi.push_back(i);
                rhs.push_back(-g[i]);
            }
        }
        if (!fi.empty()) {
            solveFree(H, fi, rhs);
            for (size_t k = 0; k < fi.size(); ++k) d[fi[k]] = rhs[k];
        }
        const double fx = f(x);
        double a = 1.0;
        for (;;) {
            double gd = 0;
            for (int i = 0; i < n; ++i) {
                xn[i] = std::clamp(x[i] + a * d[i], lo[i], hi[i]);
                gd += g[i] * (xn[i] - x[i]);
            }
            if (f(xn) <= fx + 1e-4 * gd || a < 1e-10) break;
            a *= 0.5;
        }
        x.swap(xn);
    }
    return it;
}

}  // namespace

int corridorSmooth(const std::vector<Sim>& P, const Sim& radius, double tau,
                   std::vector<Sim>& S) {
    const int n = (int)P.size();
    S = P;
    if (n < 4 || tau <= 0) return 0;
    std::vector<Sim> init = gaussianSmooth(P, tau / 2);
    int iters = 0;
    double Sim::*fields[4] = {&Sim::tx, &Sim::ty, &Sim::a, &Sim::ls};
    const double r[4] = {radius.tx, radius.ty, radius.a, radius.ls};
    std::vector<double> p(n), x(n);
    for (int c = 0; c < 4; ++c) {
        for (int i = 0; i < n; ++i) {
            p[i] = P[i].*fields[c];
            x[i] = init[i].*fields[c];
        }
        iters = std::max(iters, corridorColumn(p, r[c], tau, x));
        for (int i = 0; i < n; ++i) S[i].*fields[c] = x[i];
    }
    return iters;
}

// Smallest zoom (about the aperture centre) at which the warped picture
// covers the whole aperture for frame warp W.
static double coverZoom(const cv::Matx33d& W, double hw, double hh, double maxZoom) {
    const cv::Matx33d Wi = W.inv();
    auto covers = [&](double z) {
        const double cx[4] = {-hw, hw, hw, -hw}, cy[4] = {-hh, -hh, hh, hh};
        for (int k = 0; k < 4; ++k) {
            const double qx = cx[k] / z, qy = cy[k] / z;
            const double px = Wi(0, 0) * qx + Wi(0, 1) * qy + Wi(0, 2);
            const double py = Wi(1, 0) * qx + Wi(1, 1) * qy + Wi(1, 2);
            if (std::abs(px) > hw + 1e-6 || std::abs(py) > hh + 1e-6) return false;
        }
        return true;
    };
    if (covers(1.0)) return 1.0;
    if (!covers(maxZoom)) return maxZoom;
    double lo = 1.0, hi = maxZoom;
    for (int it = 0; it < 40; ++it) {
        const double mid = 0.5 * (lo + hi);
        (covers(mid) ? hi : lo) = mid;
    }
    return hi;
}

Warps computeWarps(const Analysis& an, const SmoothParams& sp) {
    Warps out;
    const int n = an.frames();
    out.w.assign(n, cv::Matx33d::eye());
    std::vector<int> bounds = an.cuts;
    bounds.push_back(n);
    const double hw = an.aperture.width / 2.0, hh = an.aperture.height / 2.0;
    const double fps = an.fps > 0 ? an.fps : kFallbackFps;
    // 0.9: matches the feel of the earlier Gaussian smoothing of the same length
    const double tau = 0.9 * sp.smoothSec * fps;

    // Correction limits. A rotation is limited so that it moves the picture
    // corners no further than the shift limit does.
    Sim radius;
    if (sp.maxCorrection > 0 && sp.maxCorrection < 1) {
        const double hd = std::hypot(hw, hh);
        radius.tx = sp.maxCorrection * an.aperture.width;
        radius.ty = sp.maxCorrection * an.aperture.height;
        radius.a = sp.maxCorrection * an.aperture.width / hd;
        radius.ls = std::log1p(std::min(radius.a, 0.25));
    } else {
        radius = {1e12, 1e12, 1e12, 1e12};
    }

    for (size_t sgi = 0; sgi + 1 < bounds.size(); ++sgi) {
        const int a = bounds[sgi], b = bounds[sgi + 1];
        if (b <= a) continue;
        // Camera path: frame-to-frame motions summed per component. The
        // correction S - P is then applied about the picture centre, so the
        // limit above is exactly how far the picture moves (composing the
        // transforms instead would couple large pans with rotation).
        std::vector<Sim> P(b - a);
        for (int k = 1; k < b - a; ++k) {
            const Sim& s = an.steps[a + k];
            P[k] = {P[k - 1].tx + s.tx, P[k - 1].ty + s.ty, P[k - 1].a + s.a, P[k - 1].ls + s.ls};
        }
        std::vector<Sim> S;
        corridorSmooth(P, radius, tau, S);
        double zoom = 1.0;
        for (size_t k = 0; k < P.size(); ++k) {
            if (!sp.rotation) S[k].a = P[k].a;
            if (!sp.zoom) S[k].ls = P[k].ls;
            const Sim c{S[k].tx - P[k].tx, S[k].ty - P[k].ty, S[k].a - P[k].a, S[k].ls - P[k].ls};
            out.w[a + k] = toMatrix(c);
            if (sp.border == BorderMode::ZoomToHide)
                zoom = std::max(zoom, coverZoom(out.w[a + k], hw, hh, sp.maxAutoZoom));
        }
        if (zoom > 1.0) {
            const cv::Matx33d Z(zoom, 0, 0, 0, zoom, 0, 0, 0, 1);
            for (int i = a; i < b; ++i) out.w[i] = Z * out.w[i];
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Rendering

void warpFrame(const cv::Mat& src, cv::Mat& dst, cv::Point dstOffset, const Analysis& an,
               const cv::Matx33d& warp, double kx, double ky, const RenderOptions& opt) {
    CV_Assert(src.type() == dst.type() && src.channels() == 4);
    const cv::Rect2d apAn = an.aperture;
    const cv::Point2d cAn = an.center();
    const cv::Point2d c(cAn.x * kx, cAn.y * ky);
    const cv::Rect ap((int)std::lround(apAn.x * kx), (int)std::lround(apAn.y * ky),
                      (int)std::lround(apAn.width * kx), (int)std::lround(apAn.height * ky));
    const cv::Rect apClip = ap & cv::Rect(0, 0, src.cols, src.rows);

    cv::Matx33d W = warp;
    W(0, 2) *= kx;
    W(1, 2) *= ky;
    const cv::Matx33d T(1, 0, c.x - dstOffset.x, 0, 1, c.y - dstOffset.y, 0, 0, 1);
    const cv::Matx33d Ti(1, 0, -c.x, 0, 1, -c.y, 0, 0, 1);
    const cv::Matx33d M = T * W * Ti;
    const cv::Matx23d M23(M(0, 0), M(0, 1), M(0, 2), M(1, 0), M(1, 1), M(1, 2));

    cv::Mat in;
    if (opt.maskOverscan) {
        // keep only the picture: the gate edge / neighbouring-frame strip
        // would otherwise swim around inside the visible border.
        // (A fresh buffer: assigning Mat::zeros() to a header that shares
        // src's memory would zero the host's source image in place.)
        in = cv::Mat(src.size(), src.type(), cv::Scalar::all(0));
        src(apClip).copyTo(in(apClip));
    } else {
        in = src;
    }
    cv::warpAffine(in, dst, M23, dst.size(), cv::INTER_CUBIC, cv::BORDER_CONSTANT,
                   cv::Scalar::all(0));

    if (opt.clipToAperture) {
        cv::Mat keep = cv::Mat::zeros(dst.size(), CV_8U);
        const cv::Rect apDst = (ap - dstOffset) & cv::Rect(0, 0, dst.cols, dst.rows);
        keep(apDst).setTo(255);
        dst.setTo(cv::Scalar::all(0), ~keep);
    }
    if (opt.opaque) {
        const double full = dst.depth() == CV_8U ? 255.0 : dst.depth() == CV_16U ? 65535.0 : 1.0;
        cv::Mat alpha(dst.size(), dst.depth(), cv::Scalar(full));
        cv::insertChannel(alpha, dst, 3);
    }
}

}  // namespace fs
