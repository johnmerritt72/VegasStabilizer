// Film Stabilizer: OpenFX plugin for VEGAS Pro.
//
// Workflow: apply as a Media FX (or event FX), click "Analyze clip". The
// analysis (per-frame camera motion) is stored in a hidden string parameter
// so it is saved with the project. Smoothing, rotation, border mode etc. are
// applied live at render time from that stored motion, no re-analysis needed.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "ofxsImageEffect.h"
#include "stab_core.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

namespace {

const char* kPluginId = "org.vegasstabilizer.FilmStabilizer";
const int kVersionMajor = 1, kVersionMinor = 0;

const char* kParamAnalyze = "analyze";
const char* kParamStatus = "status";
const char* kParamSmoothing = "smoothing";
const char* kParamMaxCorrection = "maxCorrection";
const char* kParamRotation = "stabilizeRotation";
const char* kParamZoom = "stabilizeZoom";
const char* kParamBorder = "borderMode";
const char* kParamMask = "maskOverscan";
const char* kParamTransparent = "transparentBorders";
const char* kParamData = "analysisData";

const int kApertureSamples = 48;

// ---------------------------------------------------------------------------
// Diagnostics log: %TEMP%\FilmStabilizer.log

void logLine(const std::string& msg) {
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    char path[MAX_PATH] = {0};
    DWORD len = GetTempPathA(MAX_PATH, path);
    if (!len) return;
    std::string p = std::string(path) + "FilmStabilizer.log";
    FILE* f = std::fopen(p.c_str(), "a");
    if (!f) return;
    std::time_t t = std::time(nullptr);
    char ts[32];
    std::strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", std::localtime(&t));
    std::fprintf(f, "%s  %s\n", ts, msg.c_str());
    std::fclose(f);
}

// The analysis text is stored on one line (';' for newlines) so the host
// can't mangle it in a single-line string parameter.
std::string encodeData(std::string s) {
    for (char& c : s)
        if (c == '\n') c = ';';
    return s;
}
std::string decodeData(std::string s) {
    for (char& c : s)
        if (c == ';') c = '\n';
    return s;
}

// Wrap an OFX image's memory as a cv::Mat (no copy). Rows are taken in memory
// order; analysis and render use the same convention, so the host's choice of
// bottom-up or top-down storage doesn't matter.
cv::Mat wrapImage(OFX::Image* img) {
    int type = -1;
    switch (img->getPixelDepth()) {
        case OFX::eBitDepthUByte: type = CV_8UC4; break;
        case OFX::eBitDepthUShort: type = CV_16UC4; break;
        case OFX::eBitDepthFloat: type = CV_32FC4; break;
        default: OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
    }
    if (img->getPixelComponents() != OFX::ePixelComponentRGBA)
        OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
    const OfxRectI b = img->getBounds();
    const int w = b.x2 - b.x1, h = b.y2 - b.y1;
    const int rb = img->getRowBytes();
    char* data = (char*)img->getPixelData();
    if (rb >= 0) return cv::Mat(h, w, type, data, (size_t)rb);
    return cv::Mat(h, w, type, data + (ptrdiff_t)(h - 1) * rb, (size_t)(-rb));
}

}  // namespace

// ===========================================================================

class FilmStabilizerPlugin : public OFX::ImageEffect {
public:
    explicit FilmStabilizerPlugin(OfxImageEffectHandle handle) : ImageEffect(handle) {
        dstClip_ = fetchClip(kOfxImageEffectOutputClipName);
        srcClip_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
        status_ = fetchStringParam(kParamStatus);
        smoothing_ = fetchDoubleParam(kParamSmoothing);
        maxCorrection_ = fetchDoubleParam(kParamMaxCorrection);
        rotation_ = fetchBooleanParam(kParamRotation);
        zoom_ = fetchBooleanParam(kParamZoom);
        border_ = fetchChoiceParam(kParamBorder);
        mask_ = fetchBooleanParam(kParamMask);
        transparent_ = fetchBooleanParam(kParamTransparent);
        data_ = fetchStringParam(kParamData);

        std::string vegasContext =
            getPropertySet().propGetString("OfxImageEffectPropVegasContext", false);
        auto* host = OFX::getImageEffectHostDescription();
        logLine("instance created; host=" + host->hostName + " vegasContext=" + vegasContext +
                " temporalClipAccess=" + std::to_string(host->temporalClipAccess) +
                " supportsTiles=" + std::to_string(host->supportsTiles));
    }

    void render(const OFX::RenderArguments& args) override;
    bool isIdentity(const OFX::IsIdentityArguments& args, OFX::Clip*& identityClip,
                    double& identityTime) override;
    void getRegionsOfInterest(const OFX::RegionsOfInterestArguments& args,
                              OFX::RegionOfInterestSetter& rois) override;
    void changedParam(const OFX::InstanceChangedArgs& args, const std::string& name) override;

private:
    std::shared_ptr<const fs::Analysis> analysis();
    std::shared_ptr<const fs::Warps> warps(const std::shared_ptr<const fs::Analysis>& an,
                                           const fs::SmoothParams& sp);
    void runAnalysis(const OFX::InstanceChangedArgs& args);
    double detectFps();

    OFX::Clip *dstClip_, *srcClip_;
    OFX::StringParam *status_, *data_;
    OFX::DoubleParam *smoothing_, *maxCorrection_;
    OFX::BooleanParam *rotation_, *zoom_, *mask_, *transparent_;
    OFX::ChoiceParam* border_;

    // caches (render may run on several threads at once)
    std::mutex cacheMutex_;
    std::string cachedText_;
    std::shared_ptr<const fs::Analysis> cachedAnalysis_;
    std::shared_ptr<const fs::Warps> cachedWarps_;
    const fs::Analysis* warpsFor_ = nullptr;
    fs::SmoothParams warpsParams_;
    std::atomic<bool> loggedRender_{false};
};

// The clip's frame rate converts the smoothing time (seconds) into frames.
// VEGAS reports 0 for the source clip's kOfxImageEffectPropFrameRate in Media
// FX, so try the other places it can come from.
double FilmStabilizerPlugin::detectFps() {
    std::ostringstream how;
    auto tryGet = [&](const char* name, auto&& f) -> double {
        double v = 0;
        try {
            v = f();
        } catch (...) {
            v = 0;
        }
        how << name << "=" << v << " ";
        return v;
    };
    double fps = tryGet("clip", [&] { return srcClip_->getFrameRate(); });
    if (!(fps > 0)) fps = tryGet("clipUnmapped", [&] { return srcClip_->getUnmappedFrameRate(); });
    if (!(fps > 0)) fps = tryGet("effect", [&] { return getFrameRate(); });
    if (!(fps > 0)) fps = tryGet("output", [&] { return dstClip_->getFrameRate(); });
    if (!(fps > 0)) {
        fps = fs::kFallbackFps;
        how << "-> fallback " << fps;
    }
    logLine("fps sources: " + how.str() + " -> using " + std::to_string(fps));
    return fps;
}

std::shared_ptr<const fs::Analysis> FilmStabilizerPlugin::analysis() {
    std::string text;
    data_->getValue(text);
    std::lock_guard<std::mutex> lock(cacheMutex_);
    if (text != cachedText_) {
        cachedText_ = text;
        cachedWarps_.reset();
        warpsFor_ = nullptr;
        auto an = std::make_shared<fs::Analysis>();
        if (!text.empty() && fs::Analysis::deserialize(decodeData(text), *an))
            cachedAnalysis_ = an;
        else
            cachedAnalysis_.reset();
    }
    return cachedAnalysis_;
}

std::shared_ptr<const fs::Warps> FilmStabilizerPlugin::warps(
    const std::shared_ptr<const fs::Analysis>& an, const fs::SmoothParams& sp) {
    std::lock_guard<std::mutex> lock(cacheMutex_);
    const bool same = cachedWarps_ && warpsFor_ == an.get() &&
                      warpsParams_.smoothSec == sp.smoothSec &&
                      warpsParams_.maxCorrection == sp.maxCorrection &&
                      warpsParams_.rotation == sp.rotation && warpsParams_.zoom == sp.zoom &&
                      warpsParams_.border == sp.border;
    if (!same) {
        cachedWarps_ = std::make_shared<fs::Warps>(fs::computeWarps(*an, sp));
        warpsFor_ = an.get();
        warpsParams_ = sp;
    }
    return cachedWarps_;
}

bool FilmStabilizerPlugin::isIdentity(const OFX::IsIdentityArguments& args,
                                      OFX::Clip*& identityClip, double& identityTime) {
    if (analysis()) return false;
    identityClip = srcClip_;  // not analysed yet: pass the picture through
    identityTime = args.time;
    return true;
}

void FilmStabilizerPlugin::getRegionsOfInterest(const OFX::RegionsOfInterestArguments& args,
                                                OFX::RegionOfInterestSetter& rois) {
    // warping can pull pixels from anywhere in the source frame
    rois.setRegionOfInterest(*srcClip_, srcClip_->getRegionOfDefinition(args.time));
}

void FilmStabilizerPlugin::render(const OFX::RenderArguments& args) {
    std::unique_ptr<OFX::Image> dst(dstClip_->fetchImage(args.time));
    std::unique_ptr<OFX::Image> src(srcClip_->fetchImage(args.time));
    if (!dst || !src) OFX::throwSuiteStatusException(kOfxStatFailed);
    if (src->getPixelDepth() != dst->getPixelDepth() ||
        src->getPixelComponents() != dst->getPixelComponents())
        OFX::throwSuiteStatusException(kOfxStatErrImageFormat);
    if ((src->getRowBytes() < 0) != (dst->getRowBytes() < 0))
        OFX::throwSuiteStatusException(kOfxStatErrImageFormat);

    cv::Mat s = wrapImage(src.get());
    cv::Mat d = wrapImage(dst.get());
    const OfxRectI sb = src->getBounds(), db = dst->getBounds();
    const cv::Point dstOffset(db.x1 - sb.x1,
                              dst->getRowBytes() >= 0 ? db.y1 - sb.y1 : sb.y2 - db.y2);

    auto an = analysis();
    const int idx = an ? (int)std::lround(args.time - an->startTime) : -1;
    if (!an || idx < 0 || idx >= an->frames()) {
        // no analysis for this frame: pass through
        if (an) logLine("render: time " + std::to_string(args.time) + " outside analysed range");
        const cv::Rect r = cv::Rect(dstOffset, d.size()) & cv::Rect(0, 0, s.cols, s.rows);
        d.setTo(cv::Scalar::all(0));
        s(r).copyTo(d(cv::Rect(r.tl() - dstOffset, r.size())));
        return;
    }

    fs::SmoothParams sp;
    sp.smoothSec = smoothing_->getValue();
    const double maxPct = maxCorrection_->getValue();
    sp.maxCorrection = maxPct >= 100.0 ? 0.0 : maxPct / 100.0;  // 100% = unlimited
    sp.rotation = rotation_->getValue();
    sp.zoom = zoom_->getValue();
    int borderIdx = 0;
    border_->getValue(borderIdx);
    sp.border = borderIdx == 1 ? fs::BorderMode::ZoomToHide : fs::BorderMode::Show;
    auto w = warps(an, sp);

    fs::RenderOptions ro;
    ro.maskOverscan = mask_->getValue();
    ro.clipToAperture = sp.border == fs::BorderMode::ZoomToHide;
    ro.opaque = !transparent_->getValue();

    // source frame size relative to the analysed size (preview resolution, proxies)
    const double kx = (double)s.cols / an->width, ky = (double)s.rows / an->height;
    if (!loggedRender_.exchange(true)) {
        const cv::Matx33d& W = w->w[idx];
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "render: time %.2f idx %d/%d src %dx%d rowBytes %d depth %d k %.3f,%.3f "
                      "smooth %.2fs fps %.2f warp [%.4f %.4f %.2f; %.4f %.4f %.2f]",
                      args.time, idx, an->frames(), s.cols, s.rows, src->getRowBytes(),
                      (int)src->getPixelDepth(), kx, ky, sp.smoothSec, an->fps, W(0, 0), W(0, 1),
                      W(0, 2), W(1, 0), W(1, 1), W(1, 2));
        logLine(buf);
    }
    fs::warpFrame(s, d, dstOffset, *an, w->w[idx], kx, ky, ro);
}

void FilmStabilizerPlugin::changedParam(const OFX::InstanceChangedArgs& args,
                                        const std::string& name) {
    if (name == kParamAnalyze) runAnalysis(args);
}

void FilmStabilizerPlugin::runAnalysis(const OFX::InstanceChangedArgs& args) {
    const auto t0 = std::chrono::steady_clock::now();
    const OfxRangeD range = srcClip_->getFrameRange();
    const double fps = detectFps();
    // VEGAS reports e.g. 0..286.5 for a 287-frame clip
    const int n = (int)std::floor(range.max - range.min + 1e-6) + 1;
    std::ostringstream info;
    info << "analyze: range " << range.min << ".." << range.max << " (" << n << " frames) fps "
         << fps << " renderScale " << args.renderScale.x << " time " << args.time;
    logLine(info.str());
    if (n < 2) {
        sendMessage(OFX::Message::eMessageError, "", "Film Stabilizer: the clip is too short.");
        return;
    }

    int fetchFailures = 0;
    auto grab = [&](int i) -> cv::Mat {
        std::unique_ptr<OFX::Image> img(srcClip_->fetchImage(range.min + i));
        if (!img) {
            ++fetchFailures;
            return {};
        }
        return fs::toGray8(wrapImage(img.get()));  // copies out of host memory
    };

    progressStart("Film Stabilizer: analyzing motion", "FilmStabilizerAnalyze");
    try {
        cv::Mat g0 = grab(0);
        if (g0.empty()) {
            progressEnd();
            logLine("analyze: could not fetch frame 0");
            sendMessage(OFX::Message::eMessageError, "",
                        "Film Stabilizer couldn't read frames from this clip. "
                        "Try applying it as a Media FX.");
            return;
        }
        logLine("analyze: frame size " + std::to_string(g0.cols) + "x" + std::to_string(g0.rows));
        fs::Analyzer analyzer(g0.cols, g0.rows, fps);
        auto sameSize = [&](const cv::Mat& g) { return !g.empty() && g.size() == g0.size(); };

        // pass 1: a spread of frames to find the film aperture inside the overscan
        const int samples = std::min(n, kApertureSamples);
        for (int k = 0; k < samples; ++k) {
            const int i = samples > 1 ? (int)std::lround(k * (n - 1.0) / (samples - 1)) : 0;
            cv::Mat g = i == 0 ? g0 : grab(i);
            if (sameSize(g)) analyzer.addApertureSample(g);
            if (!progressUpdate(0.1 * (k + 1) / samples)) throw std::runtime_error("cancelled");
        }
        // pass 2: frame-to-frame motion, in order
        for (int i = 0; i < n; ++i) {
            cv::Mat g = i == 0 ? g0 : grab(i);
            analyzer.addFrame(sameSize(g) ? g : cv::Mat());
            if (!progressUpdate(0.1 + 0.9 * (i + 1) / n)) throw std::runtime_error("cancelled");
        }
        fs::Analysis an = analyzer.finish();
        an.startTime = range.min;
        const std::string text = encodeData(an.serialize());
        progressEnd();

        data_->setValue(text);
        status_->setValue("Analyzed: " + an.summary());
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        std::ostringstream done;
        done << "analyze: done in " << ms << " ms; " << an.summary() << "; aperture "
             << an.aperture.x << "," << an.aperture.y << " " << an.aperture.width << "x"
             << an.aperture.height << "; data " << text.size() << " bytes; fetch failures "
             << fetchFailures;
        logLine(done.str());
    } catch (const std::runtime_error& e) {
        progressEnd();
        const std::string what = e.what();
        logLine("analyze: stopped: " + what);
        if (what == "cancelled")
            status_->setValue("Analysis cancelled - click Analyze clip to run it again");
        else
            sendMessage(OFX::Message::eMessageError, "", "Film Stabilizer analysis failed: " + what);
    } catch (const cv::Exception& e) {
        progressEnd();
        logLine(std::string("analyze: OpenCV error: ") + e.what());
        sendMessage(OFX::Message::eMessageError, "",
                    std::string("Film Stabilizer analysis failed: ") + e.what());
    }
}

// ===========================================================================

mDeclarePluginFactory(FilmStabilizerFactory, {}, {});

void FilmStabilizerFactory::describe(OFX::ImageEffectDescriptor& desc) {
    desc.setLabels("Film Stabilizer", "Film Stabilizer", "Film Stabilizer");
    desc.setPluginGrouping("Film Stabilizer");
    desc.setPluginDescription(
        "Stabilizes film scans. Tracks the background rather than people, restarts at "
        "splices, and can leave the borders visible for the strongest stabilization. "
        "Apply as a Media FX and click Analyze clip.");
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedBitDepth(OFX::eBitDepthUByte);
    desc.addSupportedBitDepth(OFX::eBitDepthUShort);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setSupportsMultiResolution(true);
    desc.setSupportsTiles(false);
    desc.setTemporalClipAccess(true);
    desc.setRenderTwiceAlways(false);
    desc.setSupportsMultipleClipPARs(false);
    desc.setRenderThreadSafety(OFX::eRenderFullySafe);
}

void FilmStabilizerFactory::describeInContext(OFX::ImageEffectDescriptor& desc,
                                              OFX::ContextEnum /*context*/) {
    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->setTemporalClipAccess(true);
    src->setSupportsTiles(false);
    src->setIsMask(false);

    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->setSupportsTiles(false);

    OFX::PageParamDescriptor* page = desc.definePageParam("Controls");

    auto* analyze = desc.definePushButtonParam(kParamAnalyze);
    analyze->setLabels("Analyze clip", "Analyze clip", "Analyze clip");
    analyze->setHint("Track the camera motion through the whole clip. Run it once; the "
                     "settings below then apply instantly.");
    page->addChild(*analyze);

    auto* status = desc.defineStringParam(kParamStatus);
    status->setLabels("Status", "Status", "Status");
    status->setStringType(OFX::eStringTypeLabel);
    status->setDefault("Not analyzed yet - click Analyze clip");
    status->setAnimates(false);
    status->setEvaluateOnChange(false);
    page->addChild(*status);

    auto* smooth = desc.defineDoubleParam(kParamSmoothing);
    smooth->setLabels("Smoothing (seconds)", "Smoothing", "Smoothing (seconds)");
    smooth->setHint("How long a time window camera motion is averaged over. Larger values give "
                    "calmer pans but bigger borders.");
    smooth->setDefault(0.5);
    smooth->setRange(0.05, 10.0);
    smooth->setDisplayRange(0.05, 3.0);
    smooth->setIncrement(0.05);
    smooth->setDigits(2);
    smooth->setAnimates(false);
    page->addChild(*smooth);

    auto* maxCorr = desc.defineDoubleParam(kParamMaxCorrection);
    maxCorr->setLabels("Max correction (%)", "Max correction", "Max correction (% of picture)");
    maxCorr->setHint("The furthest the picture may be moved, as a percentage of its size. "
                     "Where the camera shakes more than this, the picture follows the camera "
                     "instead of leaving the screen. 100 = no limit.");
    maxCorr->setDefault(15.0);
    maxCorr->setRange(1.0, 100.0);
    maxCorr->setDisplayRange(2.0, 50.0);
    maxCorr->setIncrement(1.0);
    maxCorr->setDigits(0);
    maxCorr->setAnimates(false);
    page->addChild(*maxCorr);

    auto* rot = desc.defineBooleanParam(kParamRotation);
    rot->setLabels("Stabilize rotation", "Rotation", "Stabilize rotation");
    rot->setDefault(true);
    rot->setAnimates(false);
    page->addChild(*rot);

    auto* zoom = desc.defineBooleanParam(kParamZoom);
    zoom->setLabels("Stabilize zoom", "Zoom", "Stabilize zoom (scale changes)");
    zoom->setDefault(true);
    zoom->setAnimates(false);
    page->addChild(*zoom);

    auto* border = desc.defineChoiceParam(kParamBorder);
    border->setLabels("Borders", "Borders", "Borders");
    border->appendOption("Show borders (strongest stabilization)");
    border->appendOption("Zoom in to hide borders (per scene)");
    border->setDefault(0);
    border->setAnimates(false);
    page->addChild(*border);

    auto* mask = desc.defineBooleanParam(kParamMask);
    mask->setLabels("Hide overscan", "Hide overscan", "Hide overscan (gate edges)");
    mask->setHint("Black out everything outside the film picture (gate edges, the strip of "
                  "the neighbouring frame) so it doesn't wobble inside the border.");
    mask->setDefault(true);
    mask->setAnimates(false);
    page->addChild(*mask);

    auto* transp = desc.defineBooleanParam(kParamTransparent);
    transp->setLabels("Transparent borders", "Transparent", "Transparent borders");
    transp->setHint("Make the border transparent instead of black, e.g. to place a blurred "
                    "copy of the clip underneath on a lower track.");
    transp->setDefault(false);
    transp->setAnimates(false);
    page->addChild(*transp);

    auto* data = desc.defineStringParam(kParamData);
    data->setLabels("Analysis data", "Analysis data", "Analysis data");
    data->setStringType(OFX::eStringTypeSingleLine);
    data->setIsSecret(true);
    data->setAnimates(false);
    data->setDefault("");
}

OFX::ImageEffect* FilmStabilizerFactory::createInstance(OfxImageEffectHandle handle,
                                                        OFX::ContextEnum /*context*/) {
    return new FilmStabilizerPlugin(handle);
}

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) {
    static FilmStabilizerFactory p(kPluginId, kVersionMajor, kVersionMinor);
    ids.push_back(&p);
}
}  // namespace Plugin
}  // namespace OFX
