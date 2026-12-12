// Compute shaders: frame interpolation (CSLuma..CSInterp), NPU thumbnail (CSDown),
// then upscale + CAS (CSUpscale / CSSharpen).
// Motion convention: motion d means B(x) ~= A(x + d), vectors stored per pixel of B.
//   CSUpscale : Lanczos2 spatial upscale from the captured frame into the aspect-fit rect.
//   CSSharpen : Contrast Adaptive Sharpening (same algorithm as AMD FidelityFX CAS).
//   CSDown    : 256x144 luma thumbnail of the captured frame (input for the NPU model)
// With --npu, an NPU model returns a 256x144 "detail" mask; CSSharpen then sharpens real
// edges/detail fully and flat areas less (flags bit0). Bit1 shows the mask as grayscale.
// To use FSR 1 later, replace CSUpscale with EASU and CSSharpen with RCAS from AMD's
// ffx_fsr1.h (MIT licensed).

cbuffer Params : register(b0)      // 80 bytes, mirrored by struct Params in main.cpp
{
    uint2 srcSize;
    uint2 dstSize;
    int2  fitOrigin;
    int2  fitSize;
    float sharpness;   // 0..1
    uint  flags;       // bit0: apply NPU mask in CSSharpen, bit1: output the mask for debugging
    float maskLo;      // sharpening scale where mask = 0 (flat areas)
    float maskHi;      // sharpening scale where mask = 1 (detail/edges)
    float phase;       // interpolation: 0 = frame A, 1 = frame B
    uint2 qSize;       // 1/4 resolution size
    float denoise;     // 0 = off .. 1 = strongest
    uint2 eSize;       // 1/8 resolution size
    float confLo;      // interpolation: warp error below this = fully trusted
    float confHi;      // ... above this = fall back to the nearest original frame
};

Texture2D<float4>      gSrc      : register(t0);
Texture2D<float4>      gSrcB     : register(t1);
Texture2D<float>       gLumaCur  : register(t2);
Texture2D<float>       gLumaPrev : register(t3);
StructuredBuffer<int2> gMvIn     : register(t4);
Texture2D<float>       gNpuMask  : register(t6);
Texture2D<float4>      gHud      : register(t7);   // stats text drawn by the CPU (flags bit2)

RWTexture2D<float4>      gDst     : register(u0);
RWTexture2D<float>       gLumaOut : register(u1);
RWStructuredBuffer<int2> gMvOut   : register(u2);

SamplerState gLin : register(s0);

static const int COARSE_R = 6;

float Luma(float3 c) { return dot(c, float3(0.299f, 0.587f, 0.114f)); }

// Catmull-Rom bicubic via 9 bilinear taps: keeps warped frames much sharper than plain bilinear.
// uv is in 0..1 of the texture, texSize in pixels. Sampler must clamp.
float3 SampleCR(Texture2D<float4> tex, float2 uv, float2 texSize)
{
    float2 pos = uv * texSize;
    float2 t1  = floor(pos - 0.5f) + 0.5f;
    float2 f   = pos - t1;
    float2 w0  = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1  = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2  = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3  = f * f * (-0.5f + 0.5f * f);
    float2 w12 = w1 + w2;
    float2 o12 = w2 / w12;
    float2 p0  = (t1 - 1.0f) / texSize;
    float2 p3  = (t1 + 2.0f) / texSize;
    float2 p12 = (t1 + o12) / texSize;
    float3 c = 0;
    c += tex.SampleLevel(gLin, float2(p0.x,  p0.y),  0).rgb * (w0.x  * w0.y);
    c += tex.SampleLevel(gLin, float2(p12.x, p0.y),  0).rgb * (w12.x * w0.y);
    c += tex.SampleLevel(gLin, float2(p3.x,  p0.y),  0).rgb * (w3.x  * w0.y);
    c += tex.SampleLevel(gLin, float2(p0.x,  p12.y), 0).rgb * (w0.x  * w12.y);
    c += tex.SampleLevel(gLin, float2(p12.x, p12.y), 0).rgb * (w12.x * w12.y);
    c += tex.SampleLevel(gLin, float2(p3.x,  p12.y), 0).rgb * (w3.x  * w12.y);
    c += tex.SampleLevel(gLin, float2(p0.x,  p3.y),  0).rgb * (w0.x  * w3.y);
    c += tex.SampleLevel(gLin, float2(p12.x, p3.y),  0).rgb * (w12.x * w3.y);
    c += tex.SampleLevel(gLin, float2(p3.x,  p3.y),  0).rgb * (w3.x  * w3.y);
    return saturate(c);
}

static const float PI = 3.14159265358979f;

// ------------------------------------------------------------------ luma pyramid
[numthreads(8, 8, 1)]
void CSLuma(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= qSize)) return;
    float s = 0;
    [unroll] for (int j = 0; j < 4; ++j)
    {
        [unroll] for (int i = 0; i < 4; ++i)
        {
            int2 p = min(int2(id.xy) * 4 + int2(i, j), int2(srcSize) - 1);
            s += Luma(gSrc.Load(int3(p, 0)).rgb);
        }
    }
    gLumaOut[id.xy] = s / 16.0f;
}

[numthreads(8, 8, 1)]
void CSLumaE(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= eSize)) return;
    int2 mx = int2(qSize) - 1;
    int2 b = int2(id.xy) * 2;
    float s = gLumaCur.Load(int3(min(b, mx), 0))
            + gLumaCur.Load(int3(min(b + int2(1, 0), mx), 0))
            + gLumaCur.Load(int3(min(b + int2(0, 1), mx), 0))
            + gLumaCur.Load(int3(min(b + int2(1, 1), mx), 0));
    gLumaOut[id.xy] = s * 0.25f;
}

// ------------------------------------------------------------------ motion estimation
[numthreads(8, 8, 1)]
void CSMotionCoarse(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= eSize)) return;
    int2 mx = int2(eSize) - 1;
    float best = 1e9f;
    int2 bd = int2(0, 0);

    for (int dy = -COARSE_R; dy <= COARSE_R; ++dy)
    {
        for (int dx = -COARSE_R; dx <= COARSE_R; ++dx)
        {
            float sad = 0;
            [unroll] for (int j = -2; j < 2; ++j)
            {
                [unroll] for (int i = -2; i < 2; ++i)
                {
                    int2 pc = clamp(int2(id.xy) + int2(i, j), int2(0, 0), mx);
                    int2 pp = clamp(int2(id.xy) + int2(i, j) + int2(dx, dy), int2(0, 0), mx);
                    sad += abs(gLumaCur.Load(int3(pc, 0)) - gLumaPrev.Load(int3(pp, 0)));
                }
            }
            sad += 0.02f * (abs(dx) + abs(dy));    // prefer small motion on ties / flat areas
            if (sad < best) { best = sad; bd = int2(dx, dy); }
        }
    }
    gMvOut[id.y * eSize.x + id.x] = bd;
}

[numthreads(8, 8, 1)]
void CSMotionRefine(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= qSize)) return;
    int2 mx = int2(qSize) - 1;
    int2 e  = min(int2(id.xy) >> 1, int2(eSize) - 1);
    int2 d0 = gMvIn[e.y * eSize.x + e.x] * 2;       // coarse vector in 1/4-res pixels

    float best = 1e9f;
    int2 bd = d0;
    for (int dy = -2; dy <= 2; ++dy)
    {
        for (int dx = -2; dx <= 2; ++dx)
        {
            int2 d = d0 + int2(dx, dy);
            float sad = 0;
            [unroll] for (int j = -2; j < 2; ++j)
            {
                [unroll] for (int i = -2; i < 2; ++i)
                {
                    int2 pc = clamp(int2(id.xy) + int2(i, j), int2(0, 0), mx);
                    int2 pp = clamp(int2(id.xy) + int2(i, j) + d, int2(0, 0), mx);
                    sad += abs(gLumaCur.Load(int3(pc, 0)) - gLumaPrev.Load(int3(pp, 0)));
                }
            }
            sad += 0.01f * (abs(dx) + abs(dy));
            if (sad < best) { best = sad; bd = d; }
        }
    }
    gMvOut[id.y * qSize.x + id.x] = bd;
}

// ------------------------------------------------------------------ interpolation
float2 MvAt(int2 p)
{
    p = clamp(p, int2(0, 0), int2(qSize) - 1);
    return float2(gMvIn[p.y * qSize.x + p.x]);
}

float2 MvBilinear(float2 posQ)
{
    float2 f  = posQ - 0.5f;
    int2   i0 = (int2)floor(f);
    float2 w  = f - float2(i0);
    float2 a = lerp(MvAt(i0),               MvAt(i0 + int2(1, 0)), w.x);
    float2 b = lerp(MvAt(i0 + int2(0, 1)),  MvAt(i0 + int2(1, 1)), w.x);
    return lerp(a, b, w.y);
}

[numthreads(8, 8, 1)]
void CSInterp(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= srcSize)) return;

    float2 sz  = float2(srcSize);
    float2 pc  = float2(id.xy) + 0.5f;
    float4 a0  = gSrc.Load(int3(id.xy, 0));
    float4 b0  = gSrcB.Load(int3(id.xy, 0));

    float3 dd = abs(a0.rgb - b0.rgb);
    float diff0 = max(max(dd.r, dd.g), dd.b);

    // Motion vector for this pixel, in full-res pixels (B(x) ~ A(x + d)).
    // Smoothing vectors across a motion boundary (tree edge vs. background) gives a vector that is
    // right for neither side and causes halos. So also try the four neighbouring blocks' vectors
    // unsmoothed and keep whichever makes the two warped frames agree best at this pixel.
    float2 fq = pc / 4.0f - 0.5f;
    int2   i0 = (int2)floor(fq);
    float2 wq = fq - float2(i0);
    float2 m00 = MvAt(i0), m10 = MvAt(i0 + int2(1, 0)), m01 = MvAt(i0 + int2(0, 1)), m11 = MvAt(i0 + int2(1, 1));
    float2 cand[5];
    cand[0] = lerp(lerp(m00, m10, wq.x), lerp(m01, m11, wq.x), wq.y) * 4.0f;   // smooth
    cand[1] = m00 * 4.0f; cand[2] = m10 * 4.0f; cand[3] = m01 * 4.0f; cand[4] = m11 * 4.0f;
    float2 d = cand[0];
    float bestErr = 1e9f;
    [unroll] for (int k = 0; k < 5; ++k)
    {
        float3 ca = gSrc.SampleLevel(gLin,  (pc + phase * cand[k])          / sz, 0).rgb;
        float3 cb = gSrcB.SampleLevel(gLin, (pc - (1.0f - phase) * cand[k]) / sz, 0).rgb;
        float3 ce = abs(ca - cb);
        float  er = max(max(ce.r, ce.g), ce.b) + (k == 0 ? 0.0f : 0.02f);   // mild preference for the smooth vector
        if (er < bestErr) { bestErr = er; d = cand[k]; }
    }
    if (diff0 < 0.02f) d = float2(0, 0);            // static pixels (HUD) stay put

    float3 aw = SampleCR(gSrc,  (pc + phase * d)          / sz, sz);
    float3 bw = SampleCR(gSrcB, (pc - (1.0f - phase) * d) / sz, sz);
    float3 blend = lerp(aw, bw, phase);

    float3 e3 = abs(aw - bw);
    float err = max(max(e3.r, e3.g), e3.b);
    float conf = 1.0f - smoothstep(confLo, confHi, err);     // heuristic reliability mask

    float3 nearest = (phase < 0.5f) ? a0.rgb : b0.rgb;
    gDst[id.xy] = float4(lerp(nearest, blend, conf), 1);
}


float Lanczos2(float x)
{
    float ax = abs(x);
    if (ax < 1e-5f) return 1.0f;
    if (ax >= 2.0f) return 0.0f;
    float px = PI * ax;
    return (sin(px) / px) * (sin(px * 0.5f) / (px * 0.5f));
}

[numthreads(8, 8, 1)]
void CSUpscale(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;

    int2 p = int2(id.xy) - fitOrigin;
    if (any(p < 0) || any(p >= fitSize))
    {
        gDst[id.xy] = float4(0, 0, 0, 1);   // letterbox bars
        return;
    }

    float2 sp = (float2(p) + 0.5f) * float2(srcSize) / float2(fitSize) - 0.5f;
    int2   b  = (int2)floor(sp);
    float2 f  = sp - float2(b);

    float wx[4], wy[4];
    float sx = 0, sy = 0;
    [unroll] for (int i = 0; i < 4; ++i)
    {
        wx[i] = Lanczos2((float)(i - 1) - f.x); sx += wx[i];
        wy[i] = Lanczos2((float)(i - 1) - f.y); sy += wy[i];
    }

    int2 maxC = int2(srcSize) - 1;
    float3 acc = 0;
    [unroll] for (int j = 0; j < 4; ++j)
    {
        [unroll] for (int k = 0; k < 4; ++k)
        {
            int2 c = clamp(b + int2(k - 1, j - 1), int2(0, 0), maxC);
            acc += gSrc.Load(int3(c, 0)).rgb * (wx[k] * wy[j]);
        }
    }
    acc /= (sx * sy);
    gDst[id.xy] = float4(saturate(acc), 1);
}

// Edge-preserving denoise (5x5 bilateral). The NPU mask, when active, lowers the strength on
// detail/edges so only flat areas get smoothed hard.
[numthreads(8, 8, 1)]
void CSDenoise(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;
    const int2 maxC = int2(dstSize) - 1;
    const int2 p = int2(id.xy);
    float3 c0 = gSrc.Load(int3(p, 0)).rgb;

    float strength = denoise;
    if (flags & 1)
    {
        float2 uv = (float2(p - fitOrigin) + 0.5f) / float2(fitSize);
        float  m  = gNpuMask.SampleLevel(gLin, uv, 0);
        strength *= lerp(1.0f, 0.25f, m);
    }
    float sr = lerp(0.02f, 0.14f, saturate(strength));     // colour tolerance
    float inv2sr2 = 1.0f / (2.0f * sr * sr);

    float3 acc = 0; float wsum = 0;
    [unroll] for (int dy = -2; dy <= 2; ++dy)
    {
        [unroll] for (int dx = -2; dx <= 2; ++dx)
        {
            float3 c  = gSrc.Load(int3(clamp(p + int2(dx, dy), int2(0, 0), maxC), 0)).rgb;
            float3 dc = c - c0;
            float  w  = exp(-float(dx * dx + dy * dy) * 0.25f) * exp(-dot(dc, dc) * inv2sr2);
            acc += c * w; wsum += w;
        }
    }
    gDst[id.xy] = float4(lerp(c0, acc / wsum, saturate(strength)), 1);
}

// 256x144 luma thumbnail (6x6 taps per output pixel) of the captured frame.
[numthreads(8, 8, 1)]
void CSDown(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(256, 144))) return;
    const float2 scale = float2(srcSize) / float2(256.0f, 144.0f);
    int2 maxC = int2(srcSize) - 1;
    float s = 0;
    [unroll] for (int j = 0; j < 6; ++j)
    {
        [unroll] for (int i = 0; i < 6; ++i)
        {
            int2 p = clamp(int2((float2(id.xy) + (float2(i, j) + 0.5f) / 6.0f) * scale), int2(0, 0), maxC);
            s += dot(gSrc.Load(int3(p, 0)).rgb, float3(0.299f, 0.587f, 0.114f));
        }
    }
    gLumaOut[id.xy] = s / 36.0f;
}

[numthreads(8, 8, 1)]
void CSSharpen(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= dstSize)) return;

    int2 maxC = int2(dstSize) - 1;
    int2 q = int2(id.xy);

    float3 b = gSrc.Load(int3(clamp(q + int2( 0, -1), 0, maxC), 0)).rgb;
    float3 d = gSrc.Load(int3(clamp(q + int2(-1,  0), 0, maxC), 0)).rgb;
    float3 e = gSrc.Load(int3(q, 0)).rgb;
    float3 f = gSrc.Load(int3(clamp(q + int2( 1,  0), 0, maxC), 0)).rgb;
    float3 h = gSrc.Load(int3(clamp(q + int2( 0,  1), 0, maxC), 0)).rgb;

    float3 mn = min(min(min(d, e), min(f, b)), h);
    float3 mx = max(max(max(d, e), max(f, b)), h);

    float3 amp = saturate(min(mn, 1.0f - mx) / max(mx, 1e-4f));
    amp = sqrt(amp);

    float  peak = -1.0f / lerp(8.0f, 5.0f, saturate(sharpness));
    if (flags & 3)
    {
        // mask lives in source space, so map through the aspect-fit rectangle
        float2 uv = (float2(q - fitOrigin) + 0.5f) / float2(fitSize);
        float  m  = gNpuMask.SampleLevel(gLin, uv, 0);
        if (flags & 2) { gDst[id.xy] = float4(m, m, m, 1); return; }
        peak = max(peak * lerp(maskLo, maskHi, m), -0.22f);   // |4w| must stay < 1
    }
    float3 w    = amp * peak;
    float3 rcpW = 1.0f / (1.0f + 4.0f * w);

    float3 outc = saturate(saturate((b + d + f + h) * w + e) * rcpW);
    if (flags & 4)   // stats HUD, top-left, composited after sharpening so it stays crisp
    {
        int2 hp = q - int2(16, 16);
        uint hw, hh; gHud.GetDimensions(hw, hh);
        if (all(hp >= 0) && all(hp < int2(hw, hh)))
        {
            float4 hc = gHud.Load(int3(hp, 0));
            outc = lerp(outc, hc.rgb, hc.a);
        }
    }
    gDst[id.xy] = float4(outc, 1);
}
