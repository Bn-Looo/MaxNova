#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#include <propvarutil.h>
#include <sapi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

template <typename T>
struct ComPtr {
    T* p = nullptr;
    ComPtr() = default;
    ~ComPtr() { reset(); }
    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;
    void reset() { if (p) { p->Release(); p = nullptr; } }
    T** put() { reset(); return &p; }
    T* operator->() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};

struct MfScope {
    bool com_init = false;
    bool mf_init = false;
    HRESULT init() {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (SUCCEEDED(hr)) {
            com_init = true;
        } else if (hr != RPC_E_CHANGED_MODE) {
            return hr;
        }
        hr = MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET);
        if (SUCCEEDED(hr)) {
            mf_init = true;
        }
        return hr;
    }
    ~MfScope() {
        if (mf_init) MFShutdown();
        if (com_init) CoUninitialize();
    }
};

void set_err(char* err, int cap, const char* msg, HRESULT hr) {
    if (!err || cap <= 0) return;
    std::snprintf(err, (size_t)cap, "%s (hr=0x%08lx)", msg, (unsigned long)hr);
}

} // namespace

extern "C" {

typedef int (*MnVideoFrameCb)(
    uint32_t width,
    uint32_t height,
    double timestamp_sec,
    const uint8_t* rgb24,
    size_t rgb24_len,
    void* user_ctx);

int mn_mf_extract_video_frames(
    const uint16_t* path_w,
    int max_frames,
    MnVideoFrameCb cb,
    void* user_ctx,
    double* out_duration_sec,
    char* err,
    int err_cap)
{
    if (!path_w || !cb || max_frames <= 0) {
        set_err(err, err_cap, "invalid arguments", E_INVALIDARG);
        return -1;
    }
    if (max_frames > 32) max_frames = 32;
    if (out_duration_sec) *out_duration_sec = 0.0;

    MfScope mf;
    HRESULT hr = mf.init();
    if (FAILED(hr)) {
        set_err(err, err_cap, "MFStartup failed", hr);
        return -2;
    }

    ComPtr<IMFAttributes> attrs;
    hr = MFCreateAttributes(attrs.put(), 2);
    if (FAILED(hr)) {
        set_err(err, err_cap, "MFCreateAttributes failed", hr);
        return -3;
    }
    (void)attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);

    ComPtr<IMFSourceReader> reader;
    hr = MFCreateSourceReaderFromURL(reinterpret_cast<LPCWSTR>(path_w), attrs.p, reader.put());
    if (FAILED(hr)) {
        set_err(err, err_cap, "MFCreateSourceReaderFromURL failed", hr);
        return -4;
    }

    (void)reader->SetStreamSelection((DWORD)MF_SOURCE_READER_ALL_STREAMS, FALSE);
    hr = reader->SetStreamSelection((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, TRUE);
    if (FAILED(hr)) {
        set_err(err, err_cap, "no video stream found", hr);
        return -5;
    }

    ComPtr<IMFMediaType> req_type;
    hr = MFCreateMediaType(req_type.put());
    if (FAILED(hr)) {
        set_err(err, err_cap, "MFCreateMediaType failed", hr);
        return -6;
    }
    (void)req_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    (void)req_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    hr = reader->SetCurrentMediaType((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, nullptr, req_type.p);
    if (FAILED(hr)) {
        set_err(err, err_cap, "SetCurrentMediaType RGB32 failed", hr);
        return -7;
    }

    ComPtr<IMFMediaType> cur_type;
    hr = reader->GetCurrentMediaType((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, cur_type.put());
    if (FAILED(hr)) {
        set_err(err, err_cap, "GetCurrentMediaType failed", hr);
        return -8;
    }

    UINT32 width = 0, height = 0;
    hr = MFGetAttributeSize(cur_type.p, MF_MT_FRAME_SIZE, &width, &height);
    if (FAILED(hr) || width == 0 || height == 0 || width > 8192 || height > 8192) {
        set_err(err, err_cap, "invalid video frame dimensions", hr);
        return -9;
    }

    LONG stride = 0;
    UINT32 stride_u32 = 0;
    if (SUCCEEDED(cur_type->GetUINT32(MF_MT_DEFAULT_STRIDE, &stride_u32))) {
        stride = (LONG)stride_u32;
    } else {
        stride = (LONG)(width * 4);
    }

    int64_t duration_100ns = 0;
    PROPVARIANT var;
    PropVariantInit(&var);
    if (SUCCEEDED(reader->GetPresentationAttribute((DWORD)MF_SOURCE_READER_MEDIASOURCE, MF_PD_DURATION, &var))) {
        if (var.vt == VT_UI8) duration_100ns = (int64_t)var.uhVal.QuadPart;
        else if (var.vt == VT_I8) duration_100ns = var.hVal.QuadPart;
    }
    PropVariantClear(&var);
    if (out_duration_sec && duration_100ns > 0) {
        *out_duration_sec = (double)duration_100ns / 10000000.0;
    }

    std::vector<int64_t> targets;
    if (duration_100ns > 0 && max_frames > 1) {
        for (int i = 0; i < max_frames; ++i) {
            double frac = (double)i / (double)(max_frames - 1);
            int64_t t = (int64_t)(frac * (double)(duration_100ns * 95 / 100));
            targets.push_back(t);
        }
    } else {
        targets.push_back(0);
    }

    std::vector<uint8_t> rgb((size_t)width * (size_t)height * 3);
    int emitted = 0;
    double last_ts = -1.0;

    auto emit_sample = [&](IMFSample* sample, LONGLONG ts_100ns) -> bool {
        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(sample->ConvertToContiguousBuffer(buf.put()))) return false;
        BYTE* raw = nullptr;
        DWORD max_len = 0, cur_len = 0;
        if (FAILED(buf->Lock(&raw, &max_len, &cur_len)) || !raw) return false;
        LONG abs_stride = stride >= 0 ? stride : -stride;
        if (abs_stride < (LONG)(width * 4)) abs_stride = (LONG)(width * 4);
        bool ok = ((size_t)abs_stride * (size_t)height <= (size_t)cur_len);
        if (ok) {
            bool bottom_up = (stride < 0);
            for (UINT32 y = 0; y < height; ++y) {
                UINT32 src_y = bottom_up ? (height - 1 - y) : y;
                const uint8_t* src_row = raw + (size_t)src_y * (size_t)abs_stride;
                uint8_t* dst_row = rgb.data() + (size_t)y * (size_t)width * 3;
                for (UINT32 x = 0; x < width; ++x) {
                    dst_row[x * 3 + 0] = src_row[x * 4 + 2]; // R (RGB32 is BGRX in LE)
                    dst_row[x * 3 + 1] = src_row[x * 4 + 1]; // G
                    dst_row[x * 3 + 2] = src_row[x * 4 + 0]; // B
                }
            }
        }
        (void)buf->Unlock();
        if (!ok) return false;
        double ts_sec = (ts_100ns >= 0) ? ((double)ts_100ns / 10000000.0) : 0.0;
        if (emitted > 0 && std::fabs(ts_sec - last_ts) < 1e-4 && duration_100ns > 1000000) {
            return true; // skip exact duplicate seek frame
        }
        last_ts = ts_sec;
        int cb_rc = cb(width, height, ts_sec, rgb.data(), rgb.size(), user_ctx);
        if (cb_rc != 0) return false;
        ++emitted;
        return true;
    };

    // For short clips (<= 30s), sequential decoding avoids H.264 single-keyframe seek collapse
    // where SetCurrentPosition snaps every target back to t=0. For longer videos (> 30s),
    // seek to each target and advance ReadSample past pre-target P-frames until ts >= target.
    if (duration_100ns > 300000000LL && targets.size() > 1) {
        for (int64_t target : targets) {
            PROPVARIANT pos;
            PropVariantInit(&pos);
            pos.vt = VT_I8;
            pos.hVal.QuadPart = target;
            HRESULT shr = reader->SetCurrentPosition(GUID_NULL, pos);
            PropVariantClear(&pos);
            if (FAILED(shr)) break;

            ComPtr<IMFSample> best_sample;
            LONGLONG best_ts = -1;
            for (int tries = 0; tries < 180; ++tries) {
                DWORD sidx = 0, flags = 0;
                LONGLONG ts = 0;
                ComPtr<IMFSample> sample;
                hr = reader->ReadSample((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &sidx, &flags, &ts, sample.put());
                if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) break;
                if (!sample) continue;
                best_sample.reset();
                best_sample.p = sample.p;
                sample.p = nullptr;
                best_ts = ts;
                if (ts + 250000LL >= target) break; // reached within 25ms of target
            }
            if (best_sample) {
                emit_sample(best_sample.p, best_ts);
            }
            if (emitted >= max_frames) break;
        }
    }

    if (emitted == 0) {
        // Sequential exact-timestamp sampling (short videos <= 30s or unseekable streams)
        PROPVARIANT zero;
        PropVariantInit(&zero);
        zero.vt = VT_I8;
        zero.hVal.QuadPart = 0;
        (void)reader->SetCurrentPosition(GUID_NULL, zero);
        PropVariantClear(&zero);

        struct Stored { double ts; std::vector<uint8_t> rgb; };
        std::vector<Stored> all;
        const int cap_frames = 900;
        for (int n = 0; n < cap_frames; ++n) {
            DWORD sidx = 0, flags = 0;
            LONGLONG ts = 0;
            ComPtr<IMFSample> sample;
            hr = reader->ReadSample((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &sidx, &flags, &ts, sample.put());
            if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) break;
            if (!sample) continue;
            ComPtr<IMFMediaBuffer> buf;
            if (FAILED(sample->ConvertToContiguousBuffer(buf.put()))) continue;
            BYTE* raw = nullptr; DWORD ml = 0, cl = 0;
            if (FAILED(buf->Lock(&raw, &ml, &cl)) || !raw) continue;
            LONG abs_stride = stride >= 0 ? stride : -stride;
            if (abs_stride < (LONG)(width * 4)) abs_stride = (LONG)(width * 4);
            if ((size_t)abs_stride * (size_t)height <= (size_t)cl) {
                Stored st;
                st.ts = (ts >= 0) ? ((double)ts / 10000000.0) : ((double)n / 30.0);
                st.rgb.resize((size_t)width * (size_t)height * 3);
                bool bottom_up = (stride < 0);
                for (UINT32 y = 0; y < height; ++y) {
                    UINT32 src_y = bottom_up ? (height - 1 - y) : y;
                    const uint8_t* src_row = raw + (size_t)src_y * (size_t)abs_stride;
                    uint8_t* dst_row = st.rgb.data() + (size_t)y * (size_t)width * 3;
                    for (UINT32 x = 0; x < width; ++x) {
                        dst_row[x * 3 + 0] = src_row[x * 4 + 2];
                        dst_row[x * 3 + 1] = src_row[x * 4 + 1];
                        dst_row[x * 3 + 2] = src_row[x * 4 + 0];
                    }
                }
                all.push_back(std::move(st));
            }
            (void)buf->Unlock();
        }
        if (!all.empty()) {
            if (out_duration_sec && *out_duration_sec <= 0.0) *out_duration_sec = all.back().ts;
            int pick = (int)std::min<size_t>(all.size(), (size_t)max_frames);
            for (int i = 0; i < pick; ++i) {
                size_t idx = (pick == 1) ? 0 : (size_t)((double)i * (double)(all.size() - 1) / (double)(pick - 1));
                if (cb(width, height, all[idx].ts, all[idx].rgb.data(), all[idx].rgb.size(), user_ctx) != 0) break;
                ++emitted;
            }
        }
    }

    if (emitted <= 0) {
        set_err(err, err_cap, "decoded 0 video frames", E_FAIL);
        return -10;
    }
    return emitted;
}

int mn_mf_decode_audio_pcm16(
    const uint16_t* path_w,
    int target_sr,
    int16_t** out_samples,
    size_t* out_count,
    int* out_sr,
    int* out_ch,
    char* err,
    int err_cap)
{
    if (!path_w || !out_samples || !out_count) {
        set_err(err, err_cap, "invalid audio args", E_INVALIDARG);
        return -1;
    }
    *out_samples = nullptr;
    *out_count = 0;
    if (out_sr) *out_sr = 0;
    if (out_ch) *out_ch = 0;
    if (target_sr <= 0) target_sr = 16000;

    MfScope mf;
    HRESULT hr = mf.init();
    if (FAILED(hr)) {
        set_err(err, err_cap, "MFStartup failed", hr);
        return -2;
    }

    ComPtr<IMFSourceReader> reader;
    hr = MFCreateSourceReaderFromURL(reinterpret_cast<LPCWSTR>(path_w), nullptr, reader.put());
    if (FAILED(hr)) {
        set_err(err, err_cap, "MFCreateSourceReaderFromURL audio failed", hr);
        return -3;
    }

    (void)reader->SetStreamSelection((DWORD)MF_SOURCE_READER_ALL_STREAMS, FALSE);
    hr = reader->SetStreamSelection((DWORD)MF_SOURCE_READER_FIRST_AUDIO_STREAM, TRUE);
    if (FAILED(hr)) {
        set_err(err, err_cap, "no audio stream found", hr);
        return -4;
    }

    ComPtr<IMFMediaType> pcm_type;
    hr = MFCreateMediaType(pcm_type.put());
    if (FAILED(hr)) {
        set_err(err, err_cap, "MFCreateMediaType failed", hr);
        return -5;
    }
    (void)pcm_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
    (void)pcm_type->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_PCM);
    (void)pcm_type->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
    (void)pcm_type->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, 1);
    (void)pcm_type->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, (UINT32)target_sr);
    hr = reader->SetCurrentMediaType((DWORD)MF_SOURCE_READER_FIRST_AUDIO_STREAM, nullptr, pcm_type.p);
    if (FAILED(hr)) {
        // Fallback: ask for native SR/channels PCM16 if resampler unavailable
        pcm_type.reset();
        hr = MFCreateMediaType(pcm_type.put());
        if (FAILED(hr)) { set_err(err, err_cap, "MFCreateMediaType fallback failed", hr); return -5; }
        (void)pcm_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
        (void)pcm_type->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_PCM);
        (void)pcm_type->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
        hr = reader->SetCurrentMediaType((DWORD)MF_SOURCE_READER_FIRST_AUDIO_STREAM, nullptr, pcm_type.p);
        if (FAILED(hr)) {
            set_err(err, err_cap, "SetCurrentMediaType PCM16 failed", hr);
            return -6;
        }
    }

    ComPtr<IMFMediaType> cur;
    hr = reader->GetCurrentMediaType((DWORD)MF_SOURCE_READER_FIRST_AUDIO_STREAM, cur.put());
    UINT32 sr = (UINT32)target_sr, ch = 1;
    if (SUCCEEDED(hr) && cur) {
        (void)cur->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &sr);
        (void)cur->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &ch);
    }

    std::vector<int16_t> pcm;
    const size_t max_samples = (size_t)sr * (size_t)ch * 300; // cap at 5 minutes
    while (pcm.size() < max_samples) {
        DWORD sidx = 0, flags = 0;
        LONGLONG ts = 0;
        ComPtr<IMFSample> sample;
        hr = reader->ReadSample((DWORD)MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &sidx, &flags, &ts, sample.put());
        if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) break;
        if (!sample) continue;
        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(sample->ConvertToContiguousBuffer(buf.put()))) continue;
        BYTE* raw = nullptr; DWORD ml = 0, cl = 0;
        if (FAILED(buf->Lock(&raw, &ml, &cl)) || !raw) continue;
        size_t n_s = cl / 2;
        if (pcm.size() + n_s > max_samples) n_s = max_samples - pcm.size();
        const int16_t* sptr = reinterpret_cast<const int16_t*>(raw);
        pcm.insert(pcm.end(), sptr, sptr + n_s);
        (void)buf->Unlock();
    }

    if (pcm.empty()) {
        set_err(err, err_cap, "decoded 0 audio samples", E_FAIL);
        return -7;
    }

    int16_t* out = static_cast<int16_t*>(std::malloc(pcm.size() * sizeof(int16_t)));
    if (!out) {
        set_err(err, err_cap, "out of memory", E_OUTOFMEMORY);
        return -8;
    }
    std::memcpy(out, pcm.data(), pcm.size() * sizeof(int16_t));
    *out_samples = out;
    *out_count = pcm.size();
    if (out_sr) *out_sr = (int)sr;
    if (out_ch) *out_ch = (int)ch;
    return 0;
}

void mn_mf_free(void* p) {
    if (p) std::free(p);
}

static std::string wide_to_utf8(const wchar_t* w) {
    if (!w || !*w) return {};
    int need = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (need <= 1) return {};
    std::string out((size_t)(need - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &out[0], need, nullptr, nullptr);
    return out;
}

static bool get_first_sapi_recognizer_token(ComPtr<ISpObjectToken>& out_tok, std::string& out_id) {
    ComPtr<ISpObjectTokenCategory> cat;
    HRESULT hr = CoCreateInstance(CLSID_SpObjectTokenCategory, nullptr, CLSCTX_ALL, IID_ISpObjectTokenCategory,
                                  reinterpret_cast<void**>(cat.put()));
    if (FAILED(hr) || !cat) return false;
    hr = cat->SetId(SPCAT_RECOGNIZERS, FALSE);
    if (FAILED(hr)) return false;
    ComPtr<IEnumSpObjectTokens> enm;
    hr = cat->EnumTokens(nullptr, nullptr, enm.put());
    if (FAILED(hr) || !enm) return false;
    ULONG fetched = 0;
    hr = enm->Next(1, out_tok.put(), &fetched);
    if (FAILED(hr) || fetched == 0 || !out_tok) return false;
    LPWSTR id_w = nullptr;
    if (SUCCEEDED(out_tok->GetId(&id_w)) && id_w) {
        std::string full = wide_to_utf8(id_w);
        CoTaskMemFree(id_w);
        auto pos = full.find_last_of("\\/");
        out_id = (pos != std::string::npos && pos + 1 < full.size()) ? full.substr(pos + 1) : full;
    } else {
        out_id = "SAPI-5.4-Recognizer";
    }
    return true;
}

int mn_sapi_probe_recognizer(char* out_id, int out_cap) {
    if (out_id && out_cap > 0) out_id[0] = '\0';
    bool com_init = false;
    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (SUCCEEDED(hr)) com_init = true;
    else if (hr != RPC_E_CHANGED_MODE) return -1;

    ComPtr<ISpObjectToken> tok;
    std::string rec_id;
    bool ok = get_first_sapi_recognizer_token(tok, rec_id);
    if (ok && out_id && out_cap > 0) {
        std::snprintf(out_id, (size_t)out_cap, "%s", rec_id.c_str());
    }
    tok.reset();
    if (com_init) CoUninitialize();
    return ok ? 0 : -2;
}

int mn_sapi_transcribe_wav(
    const wchar_t* wav_path,
    char* out_text,
    int out_cap,
    double* out_conf,
    char* out_rec_id,
    int rec_cap,
    char* err,
    int err_cap
) {
    if (out_text && out_cap > 0) out_text[0] = '\0';
    if (out_conf) *out_conf = 0.0;
    if (out_rec_id && rec_cap > 0) out_rec_id[0] = '\0';
    if (!wav_path || !*wav_path) {
        set_err(err, err_cap, "empty wav path", E_INVALIDARG);
        return -1;
    }

    bool com_init = false;
    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (SUCCEEDED(hr)) com_init = true;
    else if (hr != RPC_E_CHANGED_MODE) {
        set_err(err, err_cap, "COM init failed", hr);
        return -2;
    }

    int rc = 0;
    std::string joined;
    double conf_sum = 0.0;
    int conf_cnt = 0;

    {
        ComPtr<ISpObjectToken> tok;
        std::string rec_id;
        if (!get_first_sapi_recognizer_token(tok, rec_id)) {
            set_err(err, err_cap, "no Windows SAPI recognizer token installed", E_FAIL);
            rc = -3;
        } else {
            if (out_rec_id && rec_cap > 0) {
                std::snprintf(out_rec_id, (size_t)rec_cap, "%s", rec_id.c_str());
            }
            ComPtr<ISpRecognizer> rec;
            hr = CoCreateInstance(CLSID_SpInprocRecognizer, nullptr, CLSCTX_ALL, IID_ISpRecognizer,
                                  reinterpret_cast<void**>(rec.put()));
            if (FAILED(hr) || !rec) {
                set_err(err, err_cap, "CoCreateInstance(SpInprocRecognizer) failed", hr);
                rc = -4;
            } else if (FAILED(hr = rec->SetRecognizer(tok.p))) {
                set_err(err, err_cap, "ISpRecognizer::SetRecognizer failed", hr);
                rc = -5;
            } else {
                ComPtr<ISpStream> sp_stream;
                hr = CoCreateInstance(CLSID_SpStream, nullptr, CLSCTX_ALL, IID_ISpStream,
                                      reinterpret_cast<void**>(sp_stream.put()));
                if (FAILED(hr) || !sp_stream) {
                    set_err(err, err_cap, "CoCreateInstance(SpStream) failed", hr);
                    rc = -6;
                } else if (FAILED(hr = sp_stream->BindToFile(wav_path, SPFM_OPEN_READONLY, nullptr, nullptr, 0))) {
                    set_err(err, err_cap, "ISpStream::BindToFile failed", hr);
                    rc = -7;
                } else if (FAILED(hr = rec->SetInput(sp_stream.p, TRUE))) {
                    set_err(err, err_cap, "ISpRecognizer::SetInput failed", hr);
                    rc = -8;
                } else {
                    ComPtr<ISpRecoContext> ctx;
                    hr = rec->CreateRecoContext(ctx.put());
                    if (FAILED(hr) || !ctx) {
                        set_err(err, err_cap, "CreateRecoContext failed", hr);
                        rc = -9;
                    } else {
                        const ULONGLONG mask = SPFEI(SPEI_RECOGNITION) | SPFEI(SPEI_END_SR_STREAM);
                        ctx->SetInterest(mask, mask);
                        ctx->SetNotifyWin32Event();
                        ComPtr<ISpRecoGrammar> gram;
                        hr = ctx->CreateGrammar(1, gram.put());
                        if (FAILED(hr) || !gram) {
                            set_err(err, err_cap, "CreateGrammar failed", hr);
                            rc = -10;
                        } else if (FAILED(hr = gram->LoadDictation(nullptr, SPLO_STATIC))) {
                            set_err(err, err_cap, "LoadDictation failed", hr);
                            rc = -11;
                        } else if (FAILED(hr = gram->SetDictationState(SPRS_ACTIVE))) {
                            set_err(err, err_cap, "SetDictationState failed", hr);
                            rc = -12;
                        } else {
                            bool done = false;
                            for (int guard = 0; !done && guard < 256; ++guard) {
                                hr = ctx->WaitForNotifyEvent(15000);
                                if (hr != S_OK) break;
                                SPEVENT ev{};
                                ULONG got = 0;
                                while (ctx->GetEvents(1, &ev, &got) == S_OK && got == 1) {
                                    if (ev.eEventId == SPEI_RECOGNITION && ev.elParamType == SPET_LPARAM_IS_OBJECT && ev.lParam) {
                                        ISpRecoResult* res = reinterpret_cast<ISpRecoResult*>(ev.lParam);
                                        LPWSTR text_w = nullptr;
                                        if (SUCCEEDED(res->GetText(SP_GETWHOLEPHRASE, SP_GETWHOLEPHRASE, TRUE, &text_w, nullptr)) && text_w) {
                                            std::string utf8 = wide_to_utf8(text_w);
                                            CoTaskMemFree(text_w);
                                            if (!utf8.empty()) {
                                                if (!joined.empty()) joined.push_back(' ');
                                                joined += utf8;
                                            }
                                        }
                                        SPPHRASE* phrase = nullptr;
                                        if (SUCCEEDED(res->GetPhrase(&phrase)) && phrase) {
                                            conf_sum += (double)phrase->Rule.SREngineConfidence;
                                            conf_cnt++;
                                            CoTaskMemFree(phrase);
                                        }
                                        res->Release();
                                    } else {
                                        if (ev.elParamType == SPET_LPARAM_IS_OBJECT && ev.lParam) {
                                            reinterpret_cast<IUnknown*>(ev.lParam)->Release();
                                        } else if (ev.elParamType == SPET_LPARAM_IS_POINTER && ev.lParam) {
                                            CoTaskMemFree(reinterpret_cast<void*>(ev.lParam));
                                        }
                                        if (ev.eEventId == SPEI_END_SR_STREAM) {
                                            done = true;
                                        }
                                    }
                                }
                            }
                            (void)gram->SetDictationState(SPRS_INACTIVE);
                            (void)gram->UnloadDictation();
                        }
                    }
                    (void)rec->SetInput(nullptr, FALSE);
                }
                (void)sp_stream->Close();
            }
        }
    }

    if (com_init) CoUninitialize();
    if (rc == 0) {
        if (out_text && out_cap > 0) {
            std::snprintf(out_text, (size_t)out_cap, "%s", joined.c_str());
        }
        if (out_conf) {
            *out_conf = (conf_cnt > 0) ? (conf_sum / (double)conf_cnt) : 0.0;
        }
    }
    return rc;
}

} // extern "C"
#endif
