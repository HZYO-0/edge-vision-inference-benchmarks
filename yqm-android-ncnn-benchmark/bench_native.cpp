#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <memory>

#include "production_helpers.inc"

namespace {
constexpr jint not_reached = INT_MIN;
constexpr char log_tag[] = "YQMBench";
struct Engine {
    ncnn::UnlockedPoolAllocator blob_pool;
    ncnn::PoolAllocator workspace_pool;
    ncnn::Net model;
    int target;
    bool probe;
};
std::unique_ptr<Engine> engine;
jclass objCls;
jmethodID constructortorId;
jfieldID xId, yId, wId, hId, labelId, probId;

// Four stage durations, four NCNN statuses, and five shape fields per output.
thread_local jlong stats[23];

int64_t tick() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void reset_detection_stats() {
    std::fill(stats, stats + 4, 0);
    std::fill(stats + 4, stats + 23, not_reached);
}

void log_stage(const char* stage) {
    __android_log_print(ANDROID_LOG_INFO, log_tag, "YQM_PROBE_STAGE %s", stage);
}

jobjectArray fail(JNIEnv* env, const char* message) {
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), message);
    return nullptr;
}

bool extract(ncnn::Extractor& ex, const char* name, int index, int grid, ncnn::Mat& out) {
    if (engine->probe) log_stage(name);
    const auto start = tick();
    const int code = ex.extract(name, out);
    stats[1] += tick() - start;
    stats[5 + index] = code;
    if (engine->probe)
        __android_log_print(ANDROID_LOG_INFO, log_tag, "YQM_PROBE_RETURN %s=%d", name, code);
    const int offset = 8 + 5 * index;
    stats[offset] = out.dims;
    stats[offset + 1] = out.w;
    stats[offset + 2] = out.h;
    stats[offset + 3] = out.c;
    stats[offset + 4] = out.elempack;
    return code == 0 && !out.empty() && out.dims == 3 && out.w == 65
        && out.h == grid && out.c == grid && out.elempack == 1 && out.elemsize == sizeof(float);
}

bool bind_output(JNIEnv* env, jclass cls) {
    if (objCls) return true;
    constructortorId = env->GetMethodID(cls, "<init>", "()V");
    xId = env->GetFieldID(cls, "x", "F");
    yId = env->GetFieldID(cls, "y", "F");
    wId = env->GetFieldID(cls, "w", "F");
    hId = env->GetFieldID(cls, "h", "F");
    labelId = env->GetFieldID(cls, "label", "Ljava/lang/String;");
    probId = env->GetFieldID(cls, "prob", "F");
    if (env->ExceptionCheck()) return false;
    objCls = static_cast<jclass>(env->NewGlobalRef(cls));
    return objCls != nullptr;
}
}

extern "C" JNIEXPORT void JNICALL
Java_local_yqm_benchmark_BenchActivity_closeModel(JNIEnv*, jclass) {
    engine.reset();
}

extern "C" JNIEXPORT void JNICALL
Java_local_yqm_benchmark_BenchActivity_openModel(JNIEnv* env, jclass, jobject assets,
    jclass cls, jint target, jint threads, jboolean corrected, jboolean probe, jintArray result) {
    if (engine || !bind_output(env, cls)) {
        if (!env->ExceptionCheck()) fail(env, "Close current engine before model load");
        return;
    }
    auto candidate = std::make_unique<Engine>();
    candidate->target = target;
    candidate->probe = probe;
    const int omp_threads = probe ? ncnn::get_big_cpu_count() : threads;
    ncnn::set_omp_num_threads(omp_threads);
    auto& opt = candidate->model.opt;
    opt.lightmode = true;
    opt.num_threads = threads;
    opt.blob_allocator = &candidate->blob_pool;
    opt.workspace_allocator = &candidate->workspace_pool;
    opt.use_vulkan_compute = false;
    auto* mgr = AAssetManager_fromJava(env, assets);
    const char* param = corrected ? "yolov10-640.ncnn.param" : "yolov10.ncnn.param";
    const int param_code = candidate->model.load_param(mgr, param);
    const int bin_code = param_code == 0
        ? candidate->model.load_model(mgr, "yolov10.ncnn.bin") : not_reached;
    const jint status[] = {param_code, bin_code, threads, omp_threads, ncnn::get_omp_num_threads()};
    env->SetIntArrayRegion(result, 0, 5, status);
    if (param_code == 0 && bin_code == 0) engine = std::move(candidate);
}

extern "C" JNIEXPORT void JNICALL
Java_local_yqm_benchmark_BenchActivity_readDetectionStats(JNIEnv* env, jclass, jlongArray out) {
    env->SetLongArrayRegion(out, 0, 23, stats);
}

#include "production_detect.inc"
