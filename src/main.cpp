// WGC capture -> timestamped frame queue -> vsync-paced presentation with optional motion-
// compensated frame interpolation -> optional denoise -> Lanczos2 + CAS -> click-through overlay.
// Everything runs as Direct3D 11 compute on ONE chosen GPU (any vendor): typically a secondary GPU or
// iGPU, so the main GPU only renders the game. An optional small AI stage (OpenVINO: Intel NPU, or the
// CPU as fallback) tells CAS where sharpening is welcome.
//
// Pacing/interpolation: every captured frame is stamped with its DWM time. The presenter runs once
// per display refresh (waitable swap chain) and shows the picture that belongs at (now - latency):
// interpolated between the two bracketing frames (--interp=1) or the nearer one (--interp=0).
// Best case: cap the game at half the refresh rate (37 fps on 75 Hz) and it is doubled to 75.
//
// Usage:  upscaler.exe "<window title substring>" [--sharp=0.6] [--adapter=N]
//         upscaler.exe --pick [--interp=1] [--latency=1.25] [--conf-lo=0.08] [--conf-hi=0.30] [--snap=0.12] [--denoise=0.4] [--npu] [--npu-model=models\detail_mask.onnx] [--npu-device=NPU|CPU|...] [--adapter=N]
//                      [--npu-fps=20] [--npu-lo=0.35] [--npu-hi=1.25] [--npu-view]
// Hotkeys: Ctrl+Alt+Q quit, Ctrl+Alt+H hide/show overlay, Ctrl+Alt+N toggle NPU mask, Ctrl+Alt+I toggle interpolation, Ctrl+Alt+D toggle denoise, Ctrl+Alt+F toggle the stats HUD (--hud starts with it on).
// Quit:   Ctrl+Alt+Q (overlay is click-through and never takes focus), or close the game.
//
// NPU stage: the iGPU shrinks each (few per second) frame to a 256x144 luma thumbnail, reads it
// back, and a worker thread runs the model on the NPU. The returned 256x144 mask is uploaded as
// a texture and CSSharpen scales its strength by it. The render loop never waits for the NPU:
// it uses the newest finished mask, so a slow NPU only makes the mask a little stale.
//
// Everything runs on ONE D3D11 device created on the adapter that drives the game's monitor (override
// with --adapter=N). Windows/DWM already copies the game's frames from the render GPU to that adapter,
// so no explicit cross-adapter code is needed.

#include <windows.h>
#include <unknwn.h>
#include <d3d11_4.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <avrt.h>
#include <timeapi.h>
#include <wrl/client.h>

#include <winrt/base.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <Windows.Graphics.Capture.Interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef HAVE_OPENVINO
#include <openvino/openvino.hpp>
#endif

using Microsoft::WRL::ComPtr;
namespace wgc = winrt::Windows::Graphics::Capture;
namespace wgd = winrt::Windows::Graphics::DirectX;
namespace wgd11 = winrt::Windows::Graphics::DirectX::Direct3D11;

#define HR(expr) do { HRESULT _hr = (expr); if (FAILED(_hr)) { \
    char _m[256]; sprintf_s(_m, "%s failed: 0x%08X (line %d)", #expr, (unsigned)_hr, __LINE__); \
    throw std::runtime_error(_m); } } while (0)

// Local declaration so we don't depend on header-level name lookup quirks.
struct __declspec(uuid("A9B3D012-3DF2-4EE3-B8D1-8695F457D3C1")) IDxgiSurfaceAccess : ::IUnknown
{
    virtual HRESULT __stdcall GetInterface(GUID const& id, void** object) = 0;
};

struct Params   // matches cbuffer in scale.hlsl (80 bytes)
{
    UINT srcW, srcH, dstW, dstH;
    INT  fitX, fitY, fitW, fitH;
    float sharpness; UINT flags; float maskLo, maskHi;   // flags: bit0 use NPU mask, bit1 show mask
    float phase; UINT qW, qH; float denoise;             // phase: interpolation position, 0 = A .. 1 = B
    UINT eW, eH; float confLo, confHi;                   // interpolation reliability thresholds
};
static_assert(sizeof(Params) == 80, "Params must match the HLSL cbuffer");

constexpr UINT kMaskW = 256, kMaskH = 144;     // NPU model input/output size

// ---------------------------------------------------------------- GPU timer
struct GpuTimer
{
    ComPtr<ID3D11Query> disjoint, t0, t1;
    bool active = false, inFlight = false;
    double accumMs = 0; int samples = 0;

    void Init(ID3D11Device* dev)
    {
        D3D11_QUERY_DESC d{ D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
        HR(dev->CreateQuery(&d, &disjoint));
        d.Query = D3D11_QUERY_TIMESTAMP;
        HR(dev->CreateQuery(&d, &t0));
        HR(dev->CreateQuery(&d, &t1));
    }
    void Begin(ID3D11DeviceContext* c)
    {
        if (inFlight) return;
        c->Begin(disjoint.Get()); c->End(t0.Get()); active = true;
    }
    void End(ID3D11DeviceContext* c)
    {
        if (!active) return;
        c->End(t1.Get()); c->End(disjoint.Get());
        active = false; inFlight = true;
    }
    void Poll(ID3D11DeviceContext* c)
    {
        if (!inFlight) return;
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        if (c->GetData(disjoint.Get(), &dj, sizeof(dj), 0) != S_OK) return;
        inFlight = false;
        if (dj.Disjoint) return;
        UINT64 a = 0, b = 0;
        if (c->GetData(t0.Get(), &a, sizeof(a), 0) != S_OK) return;
        if (c->GetData(t1.Get(), &b, sizeof(b), 0) != S_OK) return;
        accumMs += double(b - a) / double(dj.Frequency) * 1000.0;
        ++samples;
    }
};

// ---------------------------------------------------------------- helpers
static LRESULT CALLBACK OverlayProc(HWND h, UINT m, WPARAM w, LPARAM l)
{
    if (m == WM_DESTROY) { PostQuitMessage(0); return 0; }
    return DefWindowProcW(h, m, w, l);
}

static std::wstring Lower(std::wstring s)
{
    for (auto& ch : s) ch = (wchar_t)towlower(ch);
    return s;
}

struct FindCtx { std::wstring needle; HWND found = nullptr; bool list = false; };

// True for our own overlay/console and for terminal windows (whose titles often echo the command line).
static bool IsOurs(HWND h)
{
    if (h == GetConsoleWindow()) return true;
    wchar_t cls[128]{};
    GetClassNameW(h, cls, 128);
    if (!wcscmp(cls, L"HybridUpscalerOverlay") || !wcscmp(cls, L"ConsoleWindowClass") ||
        !wcscmp(cls, L"CASCADIA_HOSTING_WINDOW_CLASS")) return true;
    DWORD pid = 0;
    GetWindowThreadProcessId(h, &pid);
    return pid == GetCurrentProcessId();
}

static BOOL CALLBACK EnumProc(HWND h, LPARAM lp)
{
    auto* ctx = reinterpret_cast<FindCtx*>(lp);
    if (!IsWindowVisible(h) || IsOurs(h)) return TRUE;
    wchar_t title[512]{};
    GetWindowTextW(h, title, 512);
    if (!title[0]) return TRUE;
    if (ctx->list) { wprintf(L"  %s\n", title); return TRUE; }
    if (Lower(title).find(ctx->needle) != std::wstring::npos) { ctx->found = h; return FALSE; }
    return TRUE;
}

static std::wstring ExeDir()
{
    wchar_t p[MAX_PATH]{};
    GetModuleFileNameW(nullptr, p, MAX_PATH);
    std::wstring s(p);
    return s.substr(0, s.find_last_of(L'\\'));
}

static ComPtr<ID3D11ComputeShader> CompileCS(ID3D11Device* dev, const std::wstring& path, const char* entry)
{
    ComPtr<ID3DBlob> blob, err;
    HRESULT hr = D3DCompileFromFile(path.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                    entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err);
    if (FAILED(hr))
    {
        std::string msg = err ? std::string((char*)err->GetBufferPointer(), err->GetBufferSize())
                              : "could not read shader file";
        throw std::runtime_error("Shader compile failed (" + std::string(entry) + "): " + msg);
    }
    ComPtr<ID3D11ComputeShader> cs;
    HR(dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &cs));
    return cs;
}

struct Tex
{
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
};

// Draws a short multi-line text into an RGBA8 bitmap with GDI: white text on a dark translucent box.
static void RenderHudBitmap(const std::wstring& text, std::vector<uint32_t>& px, UINT w, UINT h)
{
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = (LONG)w; bi.bmiHeader.biHeight = -(LONG)h;   // top-down
    bi.bmiHeader.biPlanes = 1; bi.bmiHeader.biBitCount = 32; bi.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    HDC dc = CreateCompatibleDC(nullptr);
    HBITMAP bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    px.assign((size_t)w * h, 0u);
    if (bmp && bits)
    {
        HGDIOBJ oldBmp = SelectObject(dc, bmp);
        HFONT font = CreateFontW(-18, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                                 CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
        HGDIOBJ oldFont = SelectObject(dc, font);
        memset(bits, 0, (size_t)w * h * 4);
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, RGB(255, 255, 255));
        RECT r{ 8, 6, (LONG)w, (LONG)h };
        DrawTextW(dc, text.c_str(), -1, &r, DT_LEFT | DT_TOP | DT_NOPREFIX);
        GdiFlush();
        const uint8_t* src = (const uint8_t*)bits;                       // BGRA
        for (size_t i = 0; i < (size_t)w * h; ++i)
        {
            const uint8_t lum = std::max({ src[i * 4], src[i * 4 + 1], src[i * 4 + 2] });
            const uint8_t a = std::max<uint8_t>(lum, 150);               // dark box behind the text
            px[i] = (uint32_t)lum | ((uint32_t)lum << 8) | ((uint32_t)lum << 16) | ((uint32_t)a << 24);   // R,G,B,A bytes
        }
        SelectObject(dc, oldFont); DeleteObject(font);
        SelectObject(dc, oldBmp);
    }
    if (bmp) DeleteObject(bmp);
    DeleteDC(dc);
}

static Tex MakeTex(ID3D11Device* dev, UINT w, UINT h, DXGI_FORMAT fmt, UINT bind)
{
    Tex t;
    D3D11_TEXTURE2D_DESC d{};
    d.Width = w; d.Height = h; d.MipLevels = 1; d.ArraySize = 1;
    d.Format = fmt; d.SampleDesc.Count = 1; d.Usage = D3D11_USAGE_DEFAULT; d.BindFlags = bind;
    HR(dev->CreateTexture2D(&d, nullptr, &t.tex));
    if (bind & D3D11_BIND_SHADER_RESOURCE) HR(dev->CreateShaderResourceView(t.tex.Get(), nullptr, &t.srv));
    if (bind & D3D11_BIND_UNORDERED_ACCESS) HR(dev->CreateUnorderedAccessView(t.tex.Get(), nullptr, &t.uav));
    return t;
}

struct Buf
{
    ComPtr<ID3D11Buffer> buf;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
};

static Buf MakeStructured(ID3D11Device* dev, UINT count, UINT stride)
{
    Buf b;
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = count * stride; d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; d.StructureByteStride = stride;
    HR(dev->CreateBuffer(&d, nullptr, &b.buf));
    D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = DXGI_FORMAT_UNKNOWN; sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    sv.Buffer.FirstElement = 0; sv.Buffer.NumElements = count;
    HR(dev->CreateShaderResourceView(b.buf.Get(), &sv, &b.srv));
    D3D11_UNORDERED_ACCESS_VIEW_DESC uv{};
    uv.Format = DXGI_FORMAT_UNKNOWN; uv.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    uv.Buffer.FirstElement = 0; uv.Buffer.NumElements = count;
    HR(dev->CreateUnorderedAccessView(b.buf.Get(), &uv, &b.uav));
    return b;
}

constexpr int kSlots = 5;      // frame ring; the live queue never exceeds 4

struct Slot
{
    Tex rgba;       // captured frame (BGRA8)
    Tex lumaQ;      // 1/4-res luma (R32F)
    Tex lumaE;      // 1/8-res luma (R32F)
    double tl = 0;  // timeline time of this frame, seconds on the QPC clock
    uint64_t id = 0;
};

struct Res        // everything that depends on the captured size
{
    UINT w = 0, h = 0, qW = 0, qH = 0, eW = 0, eH = 0;
    Slot slots[kSlots];
    Tex interp;
    Buf mvE, mvQ;
};

// ---------------------------------------------------------------- NPU worker
#ifdef HAVE_OPENVINO
class NpuWorker
{
public:
    NpuWorker(const std::string& modelPath, const std::string& device)
    {
        ov::Core core;
        auto model = core.read_model(modelPath);
        auto shape = model->input(0).get_partial_shape();
        if (!shape.is_static() || shape.get_shape() != ov::Shape{ 1, 1, kMaskH, kMaskW })
            throw std::runtime_error("NPU model input must be static float32 [1,1,144,256] (luma 0..1).");
        compiled_ = core.compile_model(model, device,
                                       ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        req_ = compiled_.create_infer_request();
        device_ = device;
        out_.assign(kMaskW * kMaskH, 255);
        th_ = std::thread([this] { Loop(); });
    }
    ~NpuWorker()
    {
        { std::lock_guard<std::mutex> l(mu_); stop_ = true; }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    bool Busy() const { return busy_.load(); }
    const std::string& Device() const { return device_; }
    static std::string AvailableDevices()
    {
        std::string r;
        try { for (auto& d : ov::Core().get_available_devices()) r += (r.empty() ? "" : ", ") + d; }
        catch (...) {}
        return r.empty() ? "none" : r;
    }

    // Copies kMaskW*kMaskH floats (rows already tightly packed). Returns false if still busy.
    bool Submit(const float* luma)
    {
        std::lock_guard<std::mutex> l(mu_);
        if (busy_) return false;
        std::copy(luma, luma + kMaskW * kMaskH, in_.begin());
        busy_ = true;
        cv_.notify_one();
        return true;
    }
    // Copies the newest finished mask (kMaskW*kMaskH bytes) if one arrived since the last call.
    bool TakeMask(std::vector<uint8_t>& dst)
    {
        std::lock_guard<std::mutex> l(mu_);
        if (!fresh_) return false;
        dst = out_; fresh_ = false;
        return true;
    }
    double LastMs() const { return lastMs_.load(); }
    int Completed() { return done_.exchange(0); }
    std::string TakeError() { std::lock_guard<std::mutex> g(mu_); std::string e; e.swap(err_); return e; }

private:
    void Loop()
    {
        for (;;)
        {
            std::unique_lock<std::mutex> l(mu_);
            cv_.wait(l, [this] { return stop_ || busy_; });
            if (stop_) return;
            l.unlock();

            try
            {
                const auto t0 = std::chrono::steady_clock::now();
                ov::Tensor t = req_.get_input_tensor();
                std::copy(in_.begin(), in_.end(), t.data<float>());
                req_.infer();
                const float* o = req_.get_output_tensor().data<float>();
                {
                    std::lock_guard<std::mutex> g(mu_);
                    for (size_t i = 0; i < out_.size(); ++i)
                        out_[i] = (uint8_t)(std::clamp(o[i], 0.0f, 1.0f) * 255.0f + 0.5f);
                    fresh_ = true;
                }
                lastMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                ++done_;
            }
            catch (const std::exception& e) { std::lock_guard<std::mutex> g(mu_); err_ = e.what(); }
            busy_ = false;
        }
    }

    ov::CompiledModel compiled_;
    ov::InferRequest req_;
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<float> in_ = std::vector<float>(kMaskW * kMaskH);
    std::vector<uint8_t> out_;
    bool stop_ = false, fresh_ = false;
    std::atomic<bool> busy_{ false };
    std::atomic<double> lastMs_{ 0.0 };
    std::atomic<int> done_{ 0 };
    std::string err_, device_;
};
#endif

static std::string ToUtf8(const std::wstring& w)
{
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

// ---------------------------------------------------------------- main
int wmain(int argc, wchar_t** argv)
{
    try
    {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        winrt::init_apartment(winrt::apartment_type::multi_threaded);

        std::wstring title; float sharp = 0.6f; int adapterOverride = -1; bool listMode = false, pickMode = false, allowCapture = false; 
        bool npuOn = false, npuView = false, interpOn = true; int npuFps = 20; float latencyFactor = 1.25f;
        float confLo = 0.08f, confHi = 0.30f, snapW = 0.12f, denoiseAmt = 0.0f;
        bool denoiseOn = true, hudOn = false;
        float npuLo = 0.35f, npuHi = 1.25f;
        std::wstring npuModel = ExeDir() + L"\\models\\detail_mask.onnx", npuDevice = L"NPU";
        auto ApplyArg = [&](const std::wstring& a)
        {
        if (a.rfind(L"--sharp=", 0) == 0) sharp = (float)_wtof(a.c_str() + 8);
        else if (a.rfind(L"--adapter=", 0) == 0) adapterOverride = _wtoi(a.c_str() + 10);
        else if (a == L"--allow-capture") allowCapture = true;
        else if (a == L"--npu") npuOn = true;
        else if (a.rfind(L"--npu=", 0) == 0) npuOn = _wtoi(a.c_str() + 6) != 0;
        else if (a.rfind(L"--interp=", 0) == 0) interpOn = _wtoi(a.c_str() + 9) != 0;
        else if (a.rfind(L"--conf-lo=", 0) == 0) confLo = (float)_wtof(a.c_str() + 10);
        else if (a.rfind(L"--conf-hi=", 0) == 0) confHi = (float)_wtof(a.c_str() + 10);
        else if (a.rfind(L"--denoise=", 0) == 0) denoiseAmt = std::clamp((float)_wtof(a.c_str() + 10), 0.0f, 1.0f);
        else if (a.rfind(L"--snap=", 0) == 0) snapW = (float)_wtof(a.c_str() + 7);
        else if (a.rfind(L"--latency=", 0) == 0) latencyFactor = (float)_wtof(a.c_str() + 10);
        else if (a == L"--npu-view") { npuOn = true; npuView = true; }
        else if (a.rfind(L"--npu-model=", 0) == 0) npuModel = a.substr(12);
        else if (a.rfind(L"--npu-device=", 0) == 0) npuDevice = a.substr(13);
        else if (a.rfind(L"--npu-fps=", 0) == 0) npuFps = std::max(1, _wtoi(a.c_str() + 10));
        else if (a.rfind(L"--npu-lo=", 0) == 0) npuLo = (float)_wtof(a.c_str() + 9);
        else if (a.rfind(L"--npu-hi=", 0) == 0) npuHi = (float)_wtof(a.c_str() + 9);
        else if (a == L"--hud") hudOn = true;
        else if (a == L"--list") listMode = true;
        else if (a == L"--pick") pickMode = true;
        else title = a;
        };
        std::vector<std::wstring> cliArgs;
        for (int i = 1; i < argc; ++i) cliArgs.push_back(argv[i]);
        for (const auto& a : cliArgs) ApplyArg(a);
        if (listMode)
        {
            wprintf(L"Visible windows:\n");
            FindCtx lc{ L"", nullptr, true };
            EnumWindows(EnumProc, reinterpret_cast<LPARAM>(&lc));
            return 0;
        }
        if (title.empty() && !pickMode)
        {
            wprintf(L"Usage: upscaler.exe \"<window title substring>\" [--sharp=0.6] [--adapter=N]\n"
                    L"       upscaler.exe --pick     (captures the window you click on within 5 s)\n"
                    L"       upscaler.exe --list     (prints visible window titles)\n");
            return 1;
        }
        if (!wgc::GraphicsCaptureSession::IsSupported())
            throw std::runtime_error("Windows Graphics Capture is not supported on this system.");

        // ---- find game window
        HWND game = nullptr;
        if (pickMode)
        {
            wprintf(L"Click the window you want to scale. Capturing it in 5 seconds...\n");
            Sleep(5000);
            HWND fg = GetForegroundWindow();
            if (!fg || IsOurs(fg))
                throw std::runtime_error("Foreground window was the console. Click the target window during the countdown.");
            game = fg;
        }
        else
        {
            FindCtx fc{ Lower(title) };
            EnumWindows(EnumProc, reinterpret_cast<LPARAM>(&fc));
            if (!fc.found) throw std::runtime_error("No visible window matches that title (try --list).");
            game = fc.found;
        }
        { wchar_t t[256]{}; GetWindowTextW(game, t, 256); wprintf(L"Target window: %s\n", t); }

        wprintf(L"Settings: sharp %.2f | denoise %.2f | interp %d | latency %.2f | conf %.2f-%.2f | snap %.2f | npu %d\n",
                sharp, denoiseAmt, interpOn ? 1 : 0, latencyFactor, confLo, confHi, snapW, npuOn ? 1 : 0);

        // ---- choose the GPU that runs the pipeline (any vendor)
        // Default: a hardware adapter that drives the monitor the game is on, so the finished picture
        // needs no cross-GPU copy. --adapter=N forces another one (e.g. a secondary GPU when the monitor
        // is wired to the main GPU; Windows then copies the overlay across, which works but costs a bit).
        const HMONITOR gameMon = MonitorFromWindow(game, MONITOR_DEFAULTTONEAREST);
        ComPtr<IDXGIFactory6> factory;
        HR(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
        struct AdapterInfo { ComPtr<IDXGIAdapter1> a; DXGI_ADAPTER_DESC1 d{}; bool software = false, drivesMonitor = false; };
        std::vector<AdapterInfo> adapters;
        for (UINT i = 0;; ++i)
        {
            AdapterInfo ai;
            if (factory->EnumAdapters1(i, &ai.a) == DXGI_ERROR_NOT_FOUND) break;
            ai.a->GetDesc1(&ai.d);
            ai.software = (ai.d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) || ai.d.VendorId == 0x1414;
            for (UINT o = 0;; ++o)
            {
                ComPtr<IDXGIOutput> out;
                if (ai.a->EnumOutputs(o, &out) == DXGI_ERROR_NOT_FOUND) break;
                DXGI_OUTPUT_DESC od{};
                if (SUCCEEDED(out->GetDesc(&od)) && od.Monitor == gameMon) ai.drivesMonitor = true;
            }
            wprintf(L"Adapter %u: %s (vendor 0x%04X, %llu MB VRAM)%s%s\n", i, ai.d.Description, ai.d.VendorId,
                    (unsigned long long)(ai.d.DedicatedVideoMemory >> 20),
                    ai.drivesMonitor ? L" [drives the game's monitor]" : L"", ai.software ? L" [software]" : L"");
            adapters.push_back(std::move(ai));
        }
        int chosen = -1; const wchar_t* why = L"";
        if (adapterOverride >= 0)
        {
            if (adapterOverride >= (int)adapters.size()) throw std::runtime_error("--adapter index out of range (see the list above).");
            chosen = adapterOverride; why = L"chosen with --adapter";
        }
        else
        {
            for (size_t i = 0; i < adapters.size() && chosen < 0; ++i)
                if (!adapters[i].software && adapters[i].drivesMonitor) { chosen = (int)i; why = L"drives the game's monitor"; }
            for (size_t i = 0; i < adapters.size() && chosen < 0; ++i)
                if (!adapters[i].software) { chosen = (int)i; why = L"first hardware adapter"; }
        }
        if (chosen < 0) throw std::runtime_error("No usable GPU found.");
        ComPtr<IDXGIAdapter1> adapter = adapters[chosen].a;
        wprintf(L"Using adapter %d: %s (%s)\n", chosen, adapters[chosen].d.Description, why);
        int hardwareCount = 0; for (auto& x : adapters) hardwareCount += x.software ? 0 : 1;
        if (hardwareCount < 2)
            wprintf(L"Note: only one GPU is present. It works, but there is no offload benefit; the point is a second GPU.\n");
        else if (!adapters[chosen].drivesMonitor)
            wprintf(L"Note: this GPU does not drive the game's monitor; Windows copies the result across. Works, may add a little latency.\n");

        // ---- device
        ComPtr<ID3D11Device> dev;
        ComPtr<ID3D11DeviceContext> ctx;
        D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        HR(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                             D3D11_CREATE_DEVICE_BGRA_SUPPORT, &fl, 1, D3D11_SDK_VERSION,
                             &dev, nullptr, &ctx));
        for (DXGI_FORMAT f : { DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT })
        {
            D3D11_FEATURE_DATA_FORMAT_SUPPORT2 fs{ f, 0 };
            if (FAILED(dev->CheckFeatureSupport(D3D11_FEATURE_FORMAT_SUPPORT2, &fs, sizeof(fs))) ||
                !(fs.OutFormatSupport2 & D3D11_FORMAT_SUPPORT2_UAV_TYPED_STORE))
                throw std::runtime_error("This GPU/driver cannot write the texture format the compute shaders need "
                                         "(typed UAV store). Pick another adapter with --adapter=N.");
        }

        // ---- overlay window covering the game's monitor
        HMONITOR mon = gameMon;
        MONITORINFO mi{ sizeof(mi) };
        GetMonitorInfoW(mon, &mi);
        const int outW = mi.rcMonitor.right - mi.rcMonitor.left;
        const int outH = mi.rcMonitor.bottom - mi.rcMonitor.top;

        WNDCLASSW wc{};
        wc.lpfnWndProc = OverlayProc;
        wc.hInstance = GetModuleHandleW(nullptr);
        wc.lpszClassName = L"HybridUpscalerOverlay";
        RegisterClassW(&wc);
        HWND overlay = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            wc.lpszClassName, L"Overlay", WS_POPUP,
            mi.rcMonitor.left, mi.rcMonitor.top, outW, outH, nullptr, nullptr, wc.hInstance, nullptr);
        if (!overlay) throw std::runtime_error("CreateWindowEx failed.");
        SetLayeredWindowAttributes(overlay, 0, 255, LWA_ALPHA);   // lets a flip swap chain show on a layered window
        if (!allowCapture) SetWindowDisplayAffinity(overlay, WDA_EXCLUDEFROMCAPTURE); // screenshots/OBS see the overlay only with --allow-capture
        ShowWindow(overlay, SW_SHOWNOACTIVATE);
        RegisterHotKey(nullptr, 1, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'Q');
        RegisterHotKey(nullptr, 2, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'H');   // hide/show overlay
        RegisterHotKey(nullptr, 3, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'N');   // toggle NPU mask
        RegisterHotKey(nullptr, 4, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'I');   // toggle interpolation
        RegisterHotKey(nullptr, 5, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'D');   // toggle denoise
        RegisterHotKey(nullptr, 6, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'F');   // toggle stats HUD

        // ---- swap chain (flip model)
        ComPtr<IDXGIFactory2> f2;
        { ComPtr<IDXGIDevice> dd; HR(dev.As(&dd)); ComPtr<IDXGIAdapter> aa; HR(dd->GetAdapter(&aa));
          HR(aa->GetParent(IID_PPV_ARGS(&f2))); }
        DXGI_SWAP_CHAIN_DESC1 sd{};
        sd.Width = outW; sd.Height = outH; sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        sd.SampleDesc.Count = 1; sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        sd.BufferCount = 2; sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        sd.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;   // wait handle = our vsync clock
        ComPtr<IDXGISwapChain1> swap1;
        HR(f2->CreateSwapChainForHwnd(dev.Get(), overlay, &sd, nullptr, nullptr, &swap1));
        f2->MakeWindowAssociation(overlay, DXGI_MWA_NO_ALT_ENTER | DXGI_MWA_NO_WINDOW_CHANGES);
        ComPtr<IDXGISwapChain2> swap;
        HR(swap1.As(&swap));
        HR(swap->SetMaximumFrameLatency(1));
        HANDLE waitH = swap->GetFrameLatencyWaitableObject();

        // ---- shaders, constant buffer, intermediates
        const std::wstring shaderPath = ExeDir() + L"\\shaders\\scale.hlsl";
        auto csUp = CompileCS(dev.Get(), shaderPath, "CSUpscale");
        auto csSh = CompileCS(dev.Get(), shaderPath, "CSSharpen");
        auto csDown   = CompileCS(dev.Get(), shaderPath, "CSDown");
        auto csDenoise = CompileCS(dev.Get(), shaderPath, "CSDenoise");
        auto csLuma   = CompileCS(dev.Get(), shaderPath, "CSLuma");
        auto csLumaE  = CompileCS(dev.Get(), shaderPath, "CSLumaE");
        auto csCoarse = CompileCS(dev.Get(), shaderPath, "CSMotionCoarse");
        auto csRefine = CompileCS(dev.Get(), shaderPath, "CSMotionRefine");
        auto csInterp = CompileCS(dev.Get(), shaderPath, "CSInterp");

        ComPtr<ID3D11SamplerState> samp;
        { D3D11_SAMPLER_DESC s{}; s.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
          s.AddressU = s.AddressV = s.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
          s.ComparisonFunc = D3D11_COMPARISON_NEVER; s.MaxLOD = D3D11_FLOAT32_MAX;
          HR(dev->CreateSamplerState(&s, &samp)); }

        ComPtr<ID3D11Buffer> cb;
        { D3D11_BUFFER_DESC bd{}; bd.ByteWidth = sizeof(Params); bd.Usage = D3D11_USAGE_DEFAULT;
          bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; HR(dev->CreateBuffer(&bd, nullptr, &cb)); }

        Tex upscaled = MakeTex(dev.Get(), outW, outH, DXGI_FORMAT_R8G8B8A8_UNORM,
                               D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
        Tex sharpened = MakeTex(dev.Get(), outW, outH, DXGI_FORMAT_R8G8B8A8_UNORM,
                                D3D11_BIND_UNORDERED_ACCESS);

        // ---- NPU stage resources (thumbnail -> staging readback; mask texture for CAS)
        Tex thumb = MakeTex(dev.Get(), kMaskW, kMaskH, DXGI_FORMAT_R32_FLOAT,
                            D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
        Tex maskTex = MakeTex(dev.Get(), kMaskW, kMaskH, DXGI_FORMAT_R8_UNORM, D3D11_BIND_SHADER_RESOURCE);
        {   // start as "everything is detail" so the first frames look exactly like plain CAS
            std::vector<uint8_t> ones(kMaskW * kMaskH, 255);
            ctx->UpdateSubresource(maskTex.tex.Get(), 0, nullptr, ones.data(), kMaskW, 0);
        }
        ComPtr<ID3D11Texture2D> staging;
        { D3D11_TEXTURE2D_DESC d{}; d.Width = kMaskW; d.Height = kMaskH; d.MipLevels = 1; d.ArraySize = 1;
          d.Format = DXGI_FORMAT_R32_FLOAT; d.SampleDesc.Count = 1; d.Usage = D3D11_USAGE_STAGING;
          d.CPUAccessFlags = D3D11_CPU_ACCESS_READ; HR(dev->CreateTexture2D(&d, nullptr, &staging)); }
        bool stagingPending = false, maskLive = false, maskEnabled = true;
        auto lastNpu = std::chrono::steady_clock::now();
        int npuDone = 0; double npuMs = 0;
        std::vector<uint8_t> maskBytes;
        Params P{};
        P.sharpness = sharp; P.maskLo = npuLo; P.maskHi = npuHi;

#ifdef HAVE_OPENVINO
        std::unique_ptr<NpuWorker> npu;
        if (npuOn)
        {
            // The model is tiny (256x144), so any OpenVINO device works. Try the requested one (NPU by
            // default) and fall back to the CPU, so --npu also works on systems without an Intel NPU.
            wprintf(L"Loading AI mask model '%s' on %s ...\n", npuModel.c_str(), npuDevice.c_str());
            try { npu = std::make_unique<NpuWorker>(ToUtf8(npuModel), ToUtf8(npuDevice)); }
            catch (const std::exception& e)
            {
                printf("AI device '%s' unusable: %s\nAvailable OpenVINO devices: %s\n",
                       ToUtf8(npuDevice).c_str(), e.what(), NpuWorker::AvailableDevices().c_str());
                if (npuDevice != L"CPU")
                {
                    try { npu = std::make_unique<NpuWorker>(ToUtf8(npuModel), "CPU"); printf("Falling back to CPU.\n"); }
                    catch (const std::exception& e2) { printf("CPU fallback failed too: %s\n", e2.what()); }
                }
            }
            if (npu) printf("AI mask running on %s\n", npu->Device().c_str());
            else { printf("Continuing without the AI mask (plain CAS).\n"); npuOn = false; }
        }
#else
        if (npuOn)
        {
            wprintf(L"This build has no OpenVINO (see README); --npu ignored, using plain CAS.\n");
            npuOn = false;
        }
#endif

        constexpr UINT kHudW = 340, kHudH = 62;
        Tex hudTex = MakeTex(dev.Get(), kHudW, kHudH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D11_BIND_SHADER_RESOURCE);
        std::vector<uint32_t> hudPx;
        Tex denoised = MakeTex(dev.Get(), outW, outH, DXGI_FORMAT_R8G8B8A8_UNORM,
                               D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);

        GpuTimer timer; timer.Init(dev.Get());

        // ---- state that depends on the captured size
        Res res;
        std::deque<int> q;            // live frames, oldest first (indices into res.slots)
        std::vector<int> freeIdx;
        uint64_t nextId = 1, lastPairA = 0, lastPairB = 0;

        auto BuildRes = [&](UINT w, UINT h)
        {
            res = Res{};
            res.w = w; res.h = h;
            res.qW = (w + 3) / 4; res.qH = (h + 3) / 4;
            res.eW = (res.qW + 1) / 2; res.eH = (res.qH + 1) / 2;
            for (auto& s : res.slots)
            {
                s.rgba  = MakeTex(dev.Get(), w, h, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE);
                s.lumaQ = MakeTex(dev.Get(), res.qW, res.qH, DXGI_FORMAT_R32_FLOAT,
                                  D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
                s.lumaE = MakeTex(dev.Get(), res.eW, res.eH, DXGI_FORMAT_R32_FLOAT,
                                  D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
            }
            res.interp = MakeTex(dev.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM,
                                 D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
            res.mvE = MakeStructured(dev.Get(), res.eW * res.eH, 8);
            res.mvQ = MakeStructured(dev.Get(), res.qW * res.qH, 8);

            q.clear(); freeIdx.clear();
            for (int i = 0; i < kSlots; ++i) freeIdx.push_back(i);
            lastPairA = lastPairB = 0;

            const float scale = std::min((float)outW / w, (float)outH / h);
            P = Params{};
            P.srcW = w; P.srcH = h; P.dstW = outW; P.dstH = outH;
            P.fitW = (INT)(w * scale + 0.5f); P.fitH = (INT)(h * scale + 0.5f);
            P.fitX = (outW - P.fitW) / 2;     P.fitY = (outH - P.fitH) / 2;
            P.sharpness = sharp; P.maskLo = npuLo; P.maskHi = npuHi;
            P.qW = res.qW; P.qH = res.qH; P.eW = res.eW; P.eH = res.eH;
            P.confLo = confLo; P.confHi = std::max(confHi, confLo + 0.01f);
        };

        // ---- binding helpers (SRV slots 0..6, UAV slots 0..2, see scale.hlsl)
        auto ClearBindings = [&]()
        {
            ID3D11ShaderResourceView* ns[8] = {};
            ctx->CSSetShaderResources(0, 8, ns);
            ID3D11UnorderedAccessView* nu[3] = {};
            ctx->CSSetUnorderedAccessViews(0, 3, nu, nullptr);
        };
        auto SetSrv = [&](UINT slot, ID3D11ShaderResourceView* v) { ctx->CSSetShaderResources(slot, 1, &v); };
        auto SetUav = [&](UINT slot, ID3D11UnorderedAccessView* v) { ctx->CSSetUnorderedAccessViews(slot, 1, &v, nullptr); };
        auto Dispatch2D = [&](UINT w, UINT h) { ctx->Dispatch((w + 7) / 8, (h + 7) / 8, 1); };
        auto UploadParams = [&]()
        {
            P.flags = (npuOn && maskLive && maskEnabled) ? (npuView ? 3u : 1u) : 0u;
            P.denoise = denoiseOn ? denoiseAmt : 0.0f;
            if (hudOn) P.flags |= 4u;
            P.sharpness = sharp;
            ctx->UpdateSubresource(cb.Get(), 0, nullptr, &P, 0, 0);
        };

        auto RunLuma = [&](Slot& s)
        {
            ctx->CSSetShader(csLuma.Get(), nullptr, 0);
            SetSrv(0, s.rgba.srv.Get()); SetUav(1, s.lumaQ.uav.Get());
            Dispatch2D(res.qW, res.qH);
            ClearBindings();
            ctx->CSSetShader(csLumaE.Get(), nullptr, 0);
            SetSrv(2, s.lumaQ.srv.Get()); SetUav(1, s.lumaE.uav.Get());
            Dispatch2D(res.eW, res.eH);
            ClearBindings();
        };

        auto RunMotion = [&](Slot& A, Slot& B)
        {
            ctx->CSSetShader(csCoarse.Get(), nullptr, 0);
            SetSrv(2, B.lumaE.srv.Get()); SetSrv(3, A.lumaE.srv.Get()); SetUav(2, res.mvE.uav.Get());
            Dispatch2D(res.eW, res.eH);
            ClearBindings();
            ctx->CSSetShader(csRefine.Get(), nullptr, 0);
            SetSrv(2, B.lumaQ.srv.Get()); SetSrv(3, A.lumaQ.srv.Get()); SetSrv(4, res.mvE.srv.Get());
            SetUav(2, res.mvQ.uav.Get());
            Dispatch2D(res.qW, res.qH);
            ClearBindings();
        };

        // ---- Windows Graphics Capture on our (Intel) device
        const auto fmt = wgd::DirectXPixelFormat::B8G8R8A8UIntNormalized;
        wgd11::IDirect3DDevice winrtDev{ nullptr };
        {
            ComPtr<IDXGIDevice> dd; HR(dev.As(&dd));
            winrt::com_ptr<::IInspectable> insp;
            HR(CreateDirect3D11DeviceFromDXGIDevice(dd.Get(), insp.put()));
            winrtDev = insp.as<wgd11::IDirect3DDevice>();
        }
        auto interop = winrt::get_activation_factory<wgc::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
        wgc::GraphicsCaptureItem item{ nullptr };
        HR(interop->CreateForWindow(game, winrt::guid_of<wgc::GraphicsCaptureItem>(), winrt::put_abi(item)));
        auto pool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(winrtDev, fmt, 4, item.Size());
        auto session = pool.CreateCaptureSession(item);
        try { session.IsCursorCaptureEnabled(false); } catch (...) {}
        try { session.IsBorderRequired(false); } catch (...) {}   // Win11 / capability dependent
        session.StartCapture();

        // ---- pacing thread setup (this thread is the presenter)
        timeBeginPeriod(1);
        DWORD mmIdx = 0;
        HANDLE mmcss = AvSetMmThreadCharacteristicsW(L"Games", &mmIdx);
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);

        LARGE_INTEGER qpf; QueryPerformanceFrequency(&qpf);
        auto Now = [&]() { LARGE_INTEGER c; QueryPerformanceCounter(&c); return double(c.QuadPart) / double(qpf.QuadPart); };

        wprintf(L"Capturing '%s'. Output %dx%d. Interpolation %s, latency factor %.2f.\n"
                L"Ctrl+Alt+Q quits, Ctrl+Alt+H hides/shows, Ctrl+Alt+I toggles interpolation, Ctrl+Alt+N toggles the NPU mask.\n",
                title.c_str(), outW, outH, interpOn ? L"ON" : L"OFF", latencyFactor);

        // ---- timeline state
        bool haveOffset = false; double offset = 0;      // maps DWM frame time -> QPC clock
        double lastTl = 0, interval = 0;                  // smoothed source frame interval
        bool running = true, overlayShown = true;
        bool slotReady = false, presentedOnce = false, warnedNoFrames = false;
        double lastPresentNow = 0, refreshDt = 1.0 / 75.0;    // measured display refresh interval
        const ULONGLONG startTick = GetTickCount64();
        ULONGLONG lastReport = GetTickCount64();
        int outFrames = 0, srcFrames = 0, interpFrames = 0, underruns = 0;

        while (running)
        {
            DWORD r = MsgWaitForMultipleObjects(1, &waitH, FALSE, 4, QS_ALLINPUT);
            MSG msg;
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
            {
                if (msg.message == WM_QUIT) running = false;
                else if (msg.message == WM_HOTKEY)
                {
                    if (msg.wParam == 1) running = false;
                    else if (msg.wParam == 2)
                    {
                        overlayShown = !overlayShown;
                        ShowWindow(overlay, overlayShown ? SW_SHOWNOACTIVATE : SW_HIDE);
                    }
                    else if (msg.wParam == 3)
                    {
                        maskEnabled = !maskEnabled;
                        wprintf(L"NPU mask %s\n", maskEnabled ? L"ON" : L"OFF");
                    }
                    else if (msg.wParam == 6)
                    {
                        hudOn = !hudOn;
                        wprintf(L"HUD %s\n", hudOn ? L"ON" : L"OFF");
                    }
                    else if (msg.wParam == 5)
                    {
                        denoiseOn = !denoiseOn;
                        wprintf(L"Denoise %s\n", denoiseOn ? L"ON" : L"OFF");
                    }
                    else if (msg.wParam == 4)
                    {
                        interpOn = !interpOn;
                        wprintf(L"Interpolation %s\n", interpOn ? L"ON" : L"OFF");
                    }
                }
                TranslateMessage(&msg); DispatchMessageW(&msg);
            }
            if (!running || !IsWindow(game)) break;
            // Capture ingestion must not depend on the vsync handle: it may only fire after the first
            // Present, and the first Present needs a frame. slotReady stays set until we present.
            if (r == WAIT_OBJECT_0 || WaitForSingleObject(waitH, 0) == WAIT_OBJECT_0) slotReady = true;

            const double now = Now();

            // ---------------- 1. ingest newly captured frames
            while (auto fr = pool.TryGetNextFrame())
            {
                auto cs = fr.ContentSize();
                const UINT w = (UINT)cs.Width, h = (UINT)cs.Height;
                if (w == 0 || h == 0) { fr.Close(); continue; }
                if (w != res.w || h != res.h)
                {
                    BuildRes(w, h);
                    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());   // luma passes below need these
                    ctx->CSSetSamplers(0, 1, samp.GetAddressOf());
                    UploadParams();
                    pool.Recreate(winrtDev, fmt, 4, cs);
                    haveOffset = false; lastTl = 0; interval = 0;
                    wprintf(L"Source size %ux%u\n", w, h);
                }
                while (q.size() >= 4) { freeIdx.push_back(q.front()); q.pop_front(); }
                if (freeIdx.empty()) { fr.Close(); continue; }
                int si = freeIdx.back(); freeIdx.pop_back();
                Slot& s = res.slots[si];

                {
                    ComPtr<ID3D11Texture2D> ft;
                    auto access = fr.Surface().as<IDxgiSurfaceAccess>();
                    HR(access->GetInterface(IID_PPV_ARGS(&ft)));
                    D3D11_BOX box{ 0, 0, 0, w, h, 1 };
                    ctx->CopySubresourceRegion(s.rgba.tex.Get(), 0, 0, 0, 0, ft.Get(), 0, &box);
                }
                const double sysT = double(fr.SystemRelativeTime().count()) / 1e7;
                fr.Close();

                // Align DWM timestamps to our QPC clock without assuming a shared origin:
                // keep the smallest observed (now - timestamp), i.e. the least-delayed arrival.
                const double dlt = now - sysT;
                if (!haveOffset) { offset = dlt; haveOffset = true; }
                else offset = std::min(offset + 1e-6, dlt);
                s.tl = sysT + offset;
                s.id = nextId++;

                if (lastTl > 0)
                {
                    double dt = s.tl - lastTl;
                    if (dt > 0.002 && dt < 0.2) interval = (interval == 0) ? dt : interval * 0.9 + dt * 0.1;
                }
                lastTl = s.tl;

                RunLuma(s);
                q.push_back(si);
                ++srcFrames;
            }
            if (q.empty())
            {
                if (!warnedNoFrames && GetTickCount64() - startTick > 3000)
                {
                    warnedNoFrames = true;
                    wprintf(L"No frames received from the capture yet. Is the game window visible, not minimized, "
                            L"and drawing? (borderless/windowed, not exclusive fullscreen)\n");
                }
                continue;
            }
            if (!slotReady && presentedOnce) continue;     // wait for the next vsync slot

            // ---------------- 2. choose what belongs on screen right now
            const double L = (double)latencyFactor * (interval > 0 ? interval : 1.0 / 30.0);
            const double target = now - L;
            while (q.size() >= 2 && res.slots[q[1]].tl <= target)
            {
                freeIdx.push_back(q.front()); q.pop_front();
            }
            int ia = q[0], ib = -1;
            float phase = 0.0f;
            if (q.size() >= 2 && res.slots[q[0]].tl <= target)
            {
                ib = q[1];
                const double span = res.slots[ib].tl - res.slots[ia].tl;
                phase = span > 1e-6 ? (float)std::clamp((target - res.slots[ia].tl) / span, 0.0, 1.0) : 0.0f;
            }
            else if (q.size() == 1 && interval > 0 && target > res.slots[ia].tl + interval) ++underruns;

            // Snap phases that land near an original frame (0, 0.5 or 1) onto it: 0 and 1 show the
            // untouched sharp frame, 0.5 is the interpolation midpoint. Costs at most snapW/2 of a
            // source interval of timing error (~1.6 ms at 37 fps with the default 0.12).
            // (only when the source runs at ~half the refresh rate; for other ratios, e.g. 60 fps on
            // 75 Hz, snapping would repeat frames)
            const double ratio = (interval > 0 && refreshDt > 0) ? interval / refreshDt : 0.0;
            if (ib >= 0 && snapW > 0.0f && ratio > 1.8 && ratio < 2.2)
            {
                const float nearestPhase = std::round(phase * 2.0f) * 0.5f;
                if (std::fabs(phase - nearestPhase) < snapW) phase = nearestPhase;
            }
            const bool doInterp = interpOn && ib >= 0 && phase > 0.03f && phase < 0.97f;

            // ---------------- 3a. NPU: take a finished mask, collect the last thumbnail
#ifdef HAVE_OPENVINO
            if (npu)
            {
                if (npu->TakeMask(maskBytes))
                {
                    ctx->UpdateSubresource(maskTex.tex.Get(), 0, nullptr, maskBytes.data(), kMaskW, 0);
                    maskLive = true;
                }
                if (stagingPending)
                {
                    D3D11_MAPPED_SUBRESOURCE m{};
                    HRESULT mh = ctx->Map(staging.Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m);
                    if (SUCCEEDED(mh))
                    {
                        std::vector<float> tight(kMaskW * kMaskH);
                        for (UINT y = 0; y < kMaskH; ++y)
                            memcpy(&tight[y * kMaskW], (const uint8_t*)m.pData + (size_t)y * m.RowPitch, kMaskW * sizeof(float));
                        ctx->Unmap(staging.Get(), 0);
                        npu->Submit(tight.data());      // may drop if the NPU is still busy; fine
                        stagingPending = false;
                    }
                    else if (mh != DXGI_ERROR_WAS_STILL_DRAWING) stagingPending = false;
                }
            }
#endif

            // ---------------- 3b. GPU work for this refresh
            timer.Begin(ctx.Get());
            ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
            ctx->CSSetSamplers(0, 1, samp.GetAddressOf());
            P.phase = phase;
            UploadParams();

            ID3D11ShaderResourceView* shown = res.slots[ia].rgba.srv.Get();
            if (ib >= 0 && phase >= 0.5f) shown = res.slots[ib].rgba.srv.Get();

            if (doInterp)
            {
                Slot& A = res.slots[ia]; Slot& B = res.slots[ib];
                if (A.id != lastPairA || B.id != lastPairB)
                {
                    RunMotion(A, B);
                    lastPairA = A.id; lastPairB = B.id;
                }
                ctx->CSSetShader(csInterp.Get(), nullptr, 0);
                SetSrv(0, A.rgba.srv.Get()); SetSrv(1, B.rgba.srv.Get());
                SetSrv(4, res.mvQ.srv.Get());
                SetUav(0, res.interp.uav.Get());
                Dispatch2D(res.w, res.h);
                ClearBindings();
                shown = res.interp.srv.Get();
                ++interpFrames;
            }

            // Lanczos (identity at 1:1) -> CAS (optionally modulated by the NPU mask) -> backbuffer
            ctx->CSSetShader(csUp.Get(), nullptr, 0);
            SetSrv(0, shown); SetUav(0, upscaled.uav.Get());
            Dispatch2D(outW, outH);
            ClearBindings();

            ID3D11ShaderResourceView* sharpIn = upscaled.srv.Get();
            if (P.denoise > 0.0f)
            {
                ctx->CSSetShader(csDenoise.Get(), nullptr, 0);
                SetSrv(0, upscaled.srv.Get()); SetSrv(6, maskTex.srv.Get()); SetUav(0, denoised.uav.Get());
                Dispatch2D(outW, outH);
                ClearBindings();
                sharpIn = denoised.srv.Get();
            }

            ctx->CSSetShader(csSh.Get(), nullptr, 0);
            SetSrv(0, sharpIn); SetSrv(6, maskTex.srv.Get()); SetSrv(7, hudTex.srv.Get()); SetUav(0, sharpened.uav.Get());
            Dispatch2D(outW, outH);
            ClearBindings();

            // thumbnail for the NPU, taken from the newest captured frame; only when the worker is
            // idle, the previous readback was consumed and the NPU rate limit allows it
            if (npuOn && !stagingPending
#ifdef HAVE_OPENVINO
                && npu && !npu->Busy()
#endif
                && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lastNpu).count()
                       >= 1000.0 / npuFps)
            {
                ctx->CSSetShader(csDown.Get(), nullptr, 0);
                SetSrv(0, res.slots[q.back()].rgba.srv.Get()); SetUav(1, thumb.uav.Get());
                ctx->Dispatch((kMaskW + 7) / 8, (kMaskH + 7) / 8, 1);
                ClearBindings();
                ctx->CopyResource(staging.Get(), thumb.tex.Get());
                stagingPending = true;
                lastNpu = std::chrono::steady_clock::now();
            }
            timer.End(ctx.Get());

            ComPtr<ID3D11Texture2D> back;
            HR(swap->GetBuffer(0, IID_PPV_ARGS(&back)));
            ctx->CopyResource(back.Get(), sharpened.tex.Get());
            HRESULT phr = swap->Present(1, 0);
            if (FAILED(phr)) throw std::runtime_error("Present failed (device removed?).");
            slotReady = false; presentedOnce = true;
            if (lastPresentNow > 0)
            {
                const double dtp = now - lastPresentNow;
                if (dtp > 0.004 && dtp < 0.05) refreshDt = refreshDt * 0.95 + dtp * 0.05;
            }
            lastPresentNow = now;

            timer.Poll(ctx.Get());
            ++outFrames;

            const ULONGLONG tick = GetTickCount64();
            if (tick - lastReport >= 1000)
            {
                const double avg = timer.samples ? timer.accumMs / timer.samples : 0.0;
                wchar_t t[320];
                int n = swprintf_s(t, L"Upscaler | out %d | src %d | interp %d%% | underruns %d | GPU %.2f ms | delay %.1f ms | %ux%u",
                                   outFrames, srcFrames, outFrames ? interpFrames * 100 / outFrames : 0, underruns,
                                   avg, L * 1000.0, res.w, res.h);
#ifdef HAVE_OPENVINO
                if (npu)
                {
                    npuDone = npu->Completed(); npuMs = npu->LastMs();
                    std::string ne = npu->TakeError(); if (!ne.empty()) printf("NPU error: %s\n", ne.c_str());
                }
#endif
                if (npuOn && n > 0)
                    swprintf_s(t + n, 320 - n, L" | NPU %d/s, %.1f ms%s", npuDone, npuMs, maskLive ? L"" : L" (no mask yet)");
                if (hudOn)
                {
                    wchar_t ht[160];
                    swprintf_s(ht, L"%d fps out   %d fps game\n%d%% generated   %.1f ms GPU", outFrames, srcFrames,
                               outFrames ? interpFrames * 100 / outFrames : 0, avg);
                    RenderHudBitmap(ht, hudPx, kHudW, kHudH);
                    ctx->UpdateSubresource(hudTex.tex.Get(), 0, nullptr, hudPx.data(), kHudW * 4, 0);
                }
                SetConsoleTitleW(t);
                wprintf(L"%s\n", t);
                timer.accumMs = 0; timer.samples = 0;
                outFrames = srcFrames = interpFrames = underruns = 0;
                lastReport = tick;
            }
        }

        // ---- orderly shutdown: stop capture, drain the GPU, release the swap chain, then destroy the window
        session.Close();
        pool.Close();
        UnregisterHotKey(nullptr, 1);
        UnregisterHotKey(nullptr, 2);
        UnregisterHotKey(nullptr, 3);
        UnregisterHotKey(nullptr, 4);
        UnregisterHotKey(nullptr, 5);
        UnregisterHotKey(nullptr, 6);
#ifdef HAVE_OPENVINO
        npu.reset();            // stop the worker thread before the device goes away
#endif
        ctx->ClearState();
        ctx->Flush();
        swap.Reset(); swap1.Reset();
        DestroyWindow(overlay);
        if (mmcss) AvRevertMmThreadCharacteristics(mmcss);
        timeEndPeriod(1);
        return 0;
    }
    catch (const winrt::hresult_error& e)
    {
        wprintf(L"WinRT error 0x%08X: %s\n", (unsigned)e.code().value, e.message().c_str());
        return 2;
    }
    catch (const std::exception& e)
    {
        printf("Error: %s\n", e.what());
        return 2;
    }
}
