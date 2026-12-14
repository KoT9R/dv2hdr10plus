//! Dolby Vision composer on the GPU (profiles 5, 8.4, 10.0, 10.4 and 7 FEL).
//!
//! Stages per frame, all on video memory:
//!   1. reshape (ETSI GS CCM 001 5.4.2, fixed point, on 4:2:0): luma by polynomial, chroma by
//!      polynomial or MMR on luma down-sampled to the chroma grid; 16-bit result rounded to the
//!      VDR bit depth (5.4.3.3, no residual).        -> VDR Y (full res) + VDR CbCr (chroma res)
//!   2. colour (not in ETSI): VDR / 2^vdr_bit_depth, the RPU's ycc_to_rgb matrix with its offsets
//!      (-> PQ-coded L'M'S' for P5, R'G'B' for 8.x), PQ EOTF, the RPU's rgb_to_lms, then LMS ->
//!      BT.2020 RGB (`lms_to_rgb`), PQ OETF -> R'G'B' PQ BT.2020, then Y'CbCr BT.2020 NCL, limited range, 10 bit.
//!      Chroma of the VDR is up-sampled bilinearly at the stream's siting (same taps as the
//!      analysis); the output chroma is down-sampled with ETSI's luma filter of 5.4.2.3.3
//!      ([1 2 1] across, two rows averaged), which is the left-sited 4:2:0 grid.
//!   3. the HDR10+ statistics kernel on the composed frame (pre-encode statistics, output siting left).
//! The composed frame is drawn into a buffer of the encoder's pool and handed to VideoToolbox
//! (encode.m) once the GPU is done with it; with --encoder x265 it is written out as raw
//! yuv420p10le for an external encoder instead.
use std::ffi::{c_char, c_void, CStr, CString};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use metal::foreign_types::{ForeignType, ForeignTypeRef};
use metal::{Buffer, ComputePipelineState, Device, MTLResourceOptions, MTLSize, Texture};

use crate::{common, Gpu, Owner, RowTap, Slot, Source};

extern "C" {
    fn frame_dovi(f: *mut c_void, out: *mut DoviFrame) -> i32;
    fn frame_pts(f: *mut c_void) -> i64;
    fn dec_info(d: *mut c_void, out: *mut i64);
    fn pixbuf_create(w: usize, h: usize) -> *mut c_void;
    fn pixbuf_write_yuv420p10(pb: *mut c_void, fd: i32) -> i32;
    fn enc_open(path: *const c_char, w: i32, h: i32, fps: f64, speed: i32, bitrate: f64, quality: f64, key_s: f64,
                sei: *const u8, sei_len: usize, analyse: i32, err: *mut c_char, errlen: i32) -> *mut c_void;
    fn enc_dec_pop(e: *mut c_void, pb: *mut *mut c_void, idx: *mut i64, wait: i32) -> i32;
    fn enc_dec_finish(e: *mut c_void, counts: *mut i64) -> i32;
    fn enc_pixbuf(e: *mut c_void) -> *mut c_void;
    fn enc_frame(e: *mut c_void, pb: *mut c_void, pts: i64, timescale: i32, index: i64) -> i32;
    fn enc_log_count(e: *mut c_void) -> usize;
    fn enc_log_get(e: *mut c_void, i: usize, idx: *mut i64, t: *mut u64, pts: *mut i64, sync: *mut i32);
    fn now_ns() -> u64;
    fn cmdbuf_gpu_times(cmd: *mut c_void, start: *mut u64, end: *mut u64);
    fn enc_finish(e: *mut c_void, counts: *mut i64) -> i32;
    fn enc_close(e: *mut c_void);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DoviComp {
    num_pivots: i32,
    pivots: [i32; 9],
    idc: [i32; 8],
    poly_order: [i32; 8],
    mmr_order: [i32; 8],
    poly_coef: [[i64; 3]; 8],
    mmr_constant: [i64; 8],
    mmr_coef: [[[i64; 7]; 3]; 8],
}

/// Mirrors DoviFrame in shim.m; its prefix (comp[3] + the 4 depths) is the shader's Reshape.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DoviFrame {
    comp: [DoviComp; 3],
    bl_bit_depth: i32,
    coef_log2_denom: i32,
    vdr_bit_depth: i32,
    disable_residual: i32,
    bl_full_range: i32,
    pub scene_refresh: i32,
    signal_color_space: i32,
    nlq_method: i32,
    ycc_to_rgb: [f64; 9],
    ycc_offset: [f64; 3],
    rgb_to_lms: [f64; 9],
    pub l1: [i32; 3],
    el_bit_depth: i32,
    residual_slope: [i64; 3],
    residual_threshold: [i64; 3],
    residual_limit: [i64; 3],
    residual_offset: [i32; 3],
}

#[repr(C)]
struct Residual {
    slope: [i64; 3],
    threshold: [i64; 3],
    limit: [i64; 3],
    offset: [i32; 3],
    el_bit_depth: i32,
    coef_log2_denom: i32,
    enabled: i32,
}

const RESHAPE_BYTES: usize = 3 * std::mem::size_of::<DoviComp>() + 16;

const BT2020_PRIMARIES: [[f64; 2]; 3] = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]];
const D65: [f64; 2] = [0.3127, 0.3290];
const HUNT_POINTER_ESTEVEZ: Matrix = [[0.40024, 0.70760, -0.08081], [-0.22630, 1.16532, 0.04570], [0.0, 0.0, 0.91822]];

type Matrix = [[f64; 3]; 3];

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

fn inverse(m: &Matrix) -> Matrix {
    let minor = |r: usize, c: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let determinant: f64 = (0..3).map(|c| m[0][c] * minor(0, c)).sum();
    std::array::from_fn(|r| std::array::from_fn(|c| minor(c, r) / determinant))
}

fn bt2020_to_xyz() -> Matrix {
    let xyz = |[x, y]: [f64; 2]| [x / y, 1.0, (1.0 - x - y) / y];
    let primaries = BT2020_PRIMARIES.map(xyz);
    let columns: Matrix = std::array::from_fn(|r| std::array::from_fn(|c| primaries[c][r]));
    let (unmix, white) = (inverse(&columns), xyz(D65));
    let scale: [f64; 3] = std::array::from_fn(|r| (0..3).map(|k| unmix[r][k] * white[k]).sum());
    std::array::from_fn(|r| std::array::from_fn(|c| columns[r][c] * scale[c]))
}

fn lms_to_rgb() -> Matrix {
    inverse(&product(&HUNT_POINTER_ESTEVEZ, &bt2020_to_xyz()))
}

pub const COMPOSE_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct DoviComp {
    int num_pivots; int pivots[9]; int idc[8]; int poly_order[8]; int mmr_order[8];
    long poly_coef[8][3]; long mmr_constant[8]; long mmr_coef[8][3][7];
};
struct Reshape { DoviComp comp[3]; int bl_bit_depth; int coef_log2_denom; int vdr_bit_depth; int disable_residual; };
struct RowTap { uint j0; uint j1; float wv; };
struct Residual {
    long slope[3]; long threshold[3]; long limit[3]; int offset[3]; int el_bit_depth; int coef_log2_denom; int enabled;
};
constant bool two_layers [[function_constant(0)]];

typedef texture2d<ushort, access::read> Plane;

inline int layer_code(Plane layer, int channel, int x, int y) {
    const int2 last = int2(layer.get_width(), layer.get_height()) - 1;
    return int(layer.read(uint2(clamp(int2(x, y), int2(0), last)))[channel] >> 6);
}
inline int upsampled_column(Plane layer, int plane, int channel, int x, int row) {
    const int n = row >> 1;
    const bool odd = (row & 1) != 0;
    if (plane == 0) {
        const int4 taps = odd ? int4(-9, 111, 29, -3) : int4(-3, 29, 111, -9);
        const int first = odd ? n - 1 : n - 2;
        int sum = 64;
        for (int i = 0; i < 4; i++) sum += taps[i] * layer_code(layer, channel, x, first + i);
        return clamp(sum >> 7, 0, 0xffff);
    }
    const int near = layer_code(layer, channel, x, n), far = layer_code(layer, channel, x, odd ? n + 1 : n - 1);
    return (192 * near + 64 * far + 128) >> 8;
}
inline int upsampled(Plane layer, int plane, int channel, uint2 at) {
    const int n = int(at.x) >> 1, row = int(at.y);
    if ((at.x & 1u) == 0) return upsampled_column(layer, plane, channel, n, row);
    const int taps[8] = { 22, 94, -524, 2456, 2456, -524, 94, 22 };
    int sum = 2048;
    for (int i = 0; i < 8; i++) sum += taps[i] * upsampled_column(layer, plane, channel, n - 3 + i, row);
    return clamp(sum >> 12, 0, 0xffff);
}
inline long residual_of(constant Residual &N, int cmp, int code) {
    const long distance = code - N.offset[cmp];
    if (N.enabled == 0 || distance == 0) return 0;
    const long sign = distance < 0 ? -1 : 1;
    const int depth = N.el_bit_depth;
    const long scaled = (2 * distance - sign) * (1L << (10 - depth));
    const long limit = N.limit[cmp] << (11 - depth);
    const long value = scaled * N.slope[cmp] + (N.threshold[cmp] << (11 - depth)) * sign;
    return clamp(value, -limit, limit) >> (N.coef_log2_denom - 5 - depth);
}

// ETSI 5.4.2.2. The spec's loop leaves s >= the last pivot one past the last piece; that is the last piece.
inline int piece(constant DoviComp &c, int s) {
    const int n = c.num_pivots - 1;
    for (int i = 0; i < n - 1; i++)
        if (s < c.pivots[i + 1]) return i;
    return n - 1;
}
inline int clamp_pivots(constant DoviComp &c, int s) { return clamp(s, c.pivots[0], c.pivots[c.num_pivots - 1]); }

// ETSI 5.4.2.3.2, fixed point
inline long poly_map(constant DoviComp &c, int p, int s, int bd, int denom) {
    s = clamp_pivots(c, s);
    long ss = 1, vv = 0;
    int shift = 20;
    for (int i = 0; i <= c.poly_order[p]; i++) {
        vv += c.poly_coef[p][i] * (ss << shift);
        ss *= s;
        shift -= bd;
    }
    vv = vv < 0 ? 0 : vv;
    const long v = vv >> (4 + denom);
    return v > 0xffff ? 0xffff : v;
}

// ETSI 5.4.2.3.3, fixed point; s0 is the luma down-sampled to the chroma grid
inline long mmr_map(constant Reshape &R, int cmp, int p, int s0, int s1, int s2) {
    s0 = clamp_pivots(R.comp[0], s0);
    s1 = clamp_pivots(R.comp[1], s1);
    s2 = clamp_pivots(R.comp[2], s2);
    constant DoviComp &c = R.comp[cmp];
    const int bd = R.bl_bit_depth, sh1 = 20 - bd, sh2 = 20 - 2 * bd;
    const int order = c.mmr_order[p];
    long tt[22];
    tt[0] = 1L << 20;
    tt[1] = long(s0) << sh1;
    tt[2] = long(s1) << sh1;
    tt[3] = long(s2) << sh1;
    tt[4] = (long(s0) * s1) << sh2;
    tt[5] = (long(s0) * s2) << sh2;
    tt[6] = (long(s1) * s2) << sh2;
    tt[7] = (tt[4] * tt[3]) >> 20;
    if (order >= 2) {
        tt[8] = (long(s0) * s0) << sh2;
        tt[9] = (long(s1) * s1) << sh2;
        tt[10] = (long(s2) * s2) << sh2;
        tt[11] = (tt[4] * tt[4]) >> 20;
        tt[12] = (tt[5] * tt[5]) >> 20;
        tt[13] = (tt[6] * tt[6]) >> 20;
        tt[14] = (tt[7] * tt[7]) >> 20;
    }
    if (order >= 3) {
        tt[15] = (tt[1] * tt[8]) >> 20;
        tt[16] = (tt[2] * tt[9]) >> 20;
        tt[17] = (tt[3] * tt[10]) >> 20;
        tt[18] = (tt[4] * tt[11]) >> 20;
        tt[19] = (tt[5] * tt[12]) >> 20;
        tt[20] = (tt[6] * tt[13]) >> 20;
        tt[21] = (tt[7] * tt[14]) >> 20;
    }
    long rr = c.mmr_constant[p] * tt[0];
    int cnt = 1;
    for (int i = 0; i < order; i++)
        for (int j = 0; j < 7; j++)
            rr += c.mmr_coef[p][i][j] * tt[cnt++];
    rr = rr < 0 ? 0 : rr;
    const long v = rr >> (4 + R.coef_log2_denom);
    return v > 0xffff ? 0xffff : v;
}

// ETSI 5.4.3.3 without residual: 16-bit mapped value -> VDR bit depth
inline uint to_vdr(long v, int obd) {
    long h = (v + (1L << (15 - obd))) >> (16 - obd);
    const long top = (1L << obd) - 1;
    return uint(h < 0 ? 0 : (h > top ? top : h));
}

kernel void reshape_luma(texture2d<ushort, access::read> bl_y [[texture(0)]],
                         texture2d<ushort, access::write> vdr_y [[texture(1)]],
                         Plane el_y [[texture(2), function_constant(two_layers)]],
                         constant Reshape &R [[buffer(0)]],
                         constant Residual &N [[buffer(1), function_constant(two_layers)]],
                         uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= bl_y.get_width() || gid.y >= bl_y.get_height()) return;
    const int s = bl_y.read(gid).r >> 6;  // 10 bits in the MSBs
    constant DoviComp &c = R.comp[0];
    const int p = piece(c, s);  // luma mapping is always polynomial (5.3.3.1)
    long v = poly_map(c, p, s, R.bl_bit_depth, R.coef_log2_denom);
    if (two_layers) v += residual_of(N, 0, upsampled(el_y, 0, 0, gid));
    vdr_y.write(ushort4(ushort(to_vdr(v, R.vdr_bit_depth))), gid);
}

kernel void reshape_chroma(texture2d<ushort, access::read> bl_y [[texture(0)]],
                           texture2d<ushort, access::read> bl_c [[texture(1)]],
                           texture2d<ushort, access::write> vdr_c [[texture(2)]],
                           Plane el_c [[texture(3), function_constant(two_layers)]],
                           constant Reshape &R [[buffer(0)]],
                           constant Residual &N [[buffer(1), function_constant(two_layers)]],
                           uint2 gid [[thread_position_in_grid]])
{
    const uint w = bl_y.get_width(), h = bl_y.get_height();
    if (gid.x >= bl_c.get_width() || gid.y >= bl_c.get_height()) return;
    // 5.4.2.3.3: luma down-sampled to the chroma grid, edges replicated
    const uint x = 2 * gid.x, xm = x == 0 ? 0 : x - 1, xp = min(x + 1, w - 1);
    const uint y0 = 2 * gid.y, y1 = min(y0 + 1, h - 1);
    const int a = (int(bl_y.read(uint2(xm, y0)).r >> 6) + 2 * int(bl_y.read(uint2(x, y0)).r >> 6)
                   + int(bl_y.read(uint2(xp, y0)).r >> 6) + 2) >> 2;
    const int b = (int(bl_y.read(uint2(xm, y1)).r >> 6) + 2 * int(bl_y.read(uint2(x, y1)).r >> 6)
                   + int(bl_y.read(uint2(xp, y1)).r >> 6) + 2) >> 2;
    const int s0 = (a + b + 1) >> 1;
    const ushort2 cc = bl_c.read(gid).rg >> 6;
    const int s[3] = { s0, int(cc.x), int(cc.y) };
    uint o[2];
    for (int cmp = 1; cmp <= 2; cmp++) {
        constant DoviComp &c = R.comp[cmp];
        const int p = piece(c, s[cmp]);
        long v = c.idc[p] == 0 ? poly_map(c, p, s[cmp], R.bl_bit_depth, R.coef_log2_denom)
                               : mmr_map(R, cmp, p, s0, s[1], s[2]);
        if (two_layers) v += residual_of(N, cmp, upsampled(el_c, cmp, cmp - 1, gid));
        o[cmp - 1] = to_vdr(v, R.vdr_bit_depth);
    }
    vdr_c.write(ushort4(ushort(o[0]), ushort(o[1]), 0, 0), gid);
}

constant float PQ_M1 = 2610.0f / 16384.0f, PQ_M2 = 2523.0f / 4096.0f * 128.0f;
constant float PQ_C1 = 3424.0f / 4096.0f, PQ_C2 = 2413.0f / 4096.0f * 32.0f, PQ_C3 = 2392.0f / 4096.0f * 32.0f;
// normalized PQ -> linear, 1.0 = 10000 nits. Written with q = 1 - e^(1/m2) instead of p = e^(1/m2):
// 1 - c1 = c2 - c3 = 0.1640625 exactly, so L = ((K - q) / (K + c3 q))^(1/m1). The textbook form divides by
// c2 - c3 p, which near e = 1 subtracts 18.69 from 18.85 and loses ~7 bits in float32 (relative error up to
// 6e-5 at the top of the scale, against 1e-6 here); q comes from Kahan's expm1, exact for small x.
inline float3 pq_eotf(float3 e) {
    const float3 x = precise::log(max(e, 1e-30f)) * (1.0f / PQ_M2);
    const float3 u = precise::exp(x);
    const float3 q = -select((u - 1.0f) * x / precise::log(u), x, u == 1.0f);
    return precise::pow(max(0.1640625f - q, 0.0f) / (0.1640625f + PQ_C3 * q), 1.0f / PQ_M1);
}
inline float3 pq_oetf(float3 l) {
    const float3 y = precise::pow(max(l, 0.0f), PQ_M1);
    return precise::pow((PQ_C1 + PQ_C2 * y) / (1.0f + PQ_C3 * y), PQ_M2);
}

// F: [0..8] ycc_to_rgb (rows), [9..11] offsets, [12..20] lms2rgb x rgb_to_lms (rows),
//    [21..23] even-column chroma taps, [24..26] odd-column taps, [27] 1 / 2^vdr_bit_depth
kernel void color(texture2d<ushort, access::read> vdr_y [[texture(0)]],
                  texture2d<ushort, access::read> vdr_c [[texture(1)]],
                  texture2d<ushort, access::write> out_y [[texture(2)]],
                  texture2d<float, access::write> tmp_c [[texture(3)]],
                  constant float *F [[buffer(0)]],
                  const device RowTap *rows [[buffer(1)]],
                  device float *dump [[buffer(2)]],
                  constant uint &dumping [[buffer(3)]],
                  uint2 gid [[thread_position_in_grid]])
{
    const uint w = vdr_y.get_width(), h = vdr_y.get_height(), cw = vdr_c.get_width();
    if (gid.x >= w || gid.y >= h) return;
    const uint i = gid.x >> 1;
    const bool odd = (gid.x & 1u) != 0;
    const float k0 = odd ? F[24] : F[21], k1 = odd ? F[25] : F[22], k2 = odd ? F[26] : F[23];
    const RowTap rt = rows[gid.y];
    const uint cols[3] = { i == 0 ? 0 : i - 1, i, min(i + 1, cw - 1) };
    float2 v[3];
    for (uint t = 0; t < 3; t++) {
        const float2 a = float2(vdr_c.read(uint2(cols[t], rt.j0)).rg);
        const float2 b = float2(vdr_c.read(uint2(cols[t], rt.j1)).rg);
        v[t] = fma(float2(rt.wv), b - a, a);
    }
    const float2 c = fma(float2(k2), v[2], fma(float2(k1), v[1], float2(k0) * v[0]));
    const float3 e = float3(float(vdr_y.read(gid).r), c.x, c.y) * F[27] - float3(F[9], F[10], F[11]);
    const float3 n = float3(dot(float3(F[0], F[1], F[2]), e), dot(float3(F[3], F[4], F[5]), e),
                            dot(float3(F[6], F[7], F[8]), e));
    // A PQ signal is defined on [0, 1]; beyond ~1.99 the EOTF formula passes its pole (seen on noise frames
    // with the test RPUs of dovi_tool). Clamped here.
    const float3 lin = pq_eotf(clamp(n, 0.0f, 1.0f));
    const float3 rgb = max(float3(dot(float3(F[12], F[13], F[14]), lin), dot(float3(F[15], F[16], F[17]), lin),
                                  dot(float3(F[18], F[19], F[20]), lin)), 0.0f);
    const float3 p = clamp(pq_oetf(rgb), 0.0f, 1.0f);
    const float yp = 0.2627f * p.x + 0.6780f * p.y + 0.0593f * p.z;
    const float cb = (p.z - yp) / 1.8814f, cr = (p.x - yp) / 1.4746f;
    const uint y10 = uint(clamp(rint(64.0f + 876.0f * yp), 64.0f, 940.0f));
    out_y.write(ushort4(ushort(y10 << 6)), gid);
    tmp_c.write(float4(cb, cr, 0.0f, 0.0f), gid);
    if (dumping != 0) {
        const uint k = 3 * (gid.y * w + gid.x);
        dump[k] = p.x;
        dump[k + 1] = p.y;
        dump[k + 2] = p.z;
    }
}

// 4:2:0 down-sampling with ETSI's luma filter (5.4.2.3.3): [1 2 1] across, two rows averaged.
kernel void chroma_down(texture2d<float, access::read> tmp_c [[texture(0)]],
                        texture2d<ushort, access::write> out_c [[texture(1)]],
                        uint2 gid [[thread_position_in_grid]])
{
    const uint w = tmp_c.get_width(), h = tmp_c.get_height();
    if (gid.x >= out_c.get_width() || gid.y >= out_c.get_height()) return;
    const uint x = 2 * gid.x, xm = x == 0 ? 0 : x - 1, xp = min(x + 1, w - 1);
    const uint y0 = 2 * gid.y, y1 = min(y0 + 1, h - 1);
    const float2 s = (tmp_c.read(uint2(xm, y0)).rg + 2.0f * tmp_c.read(uint2(x, y0)).rg + tmp_c.read(uint2(xp, y0)).rg
                      + tmp_c.read(uint2(xm, y1)).rg + 2.0f * tmp_c.read(uint2(x, y1)).rg + tmp_c.read(uint2(xp, y1)).rg)
                     * 0.125f;
    const uint2 q = uint2(clamp(rint(512.0f + 896.0f * s), 64.0f, 960.0f));
    out_c.write(ushort4(ushort(q.x << 6), ushort(q.y << 6), 0, 0), gid);
}
"#;

pub struct Composer {
    reshape_y: ComputePipelineState,
    reshape_c: ComputePipelineState,
    color: ComputePipelineState,
    chroma_down: ComputePipelineState,
    rows: Buffer,
    hw: [f32; 6],
    w: usize,
    h: usize,
    two_layers: bool,
}

/// Per in-flight frame: the RPU and colour constants, VDR planes, the float chroma plane, a dump buffer.
pub struct ComposeSlot {
    reshape: Buffer,
    residual: Buffer,
    consts: Buffer,
    pub vdr_y: Texture,
    pub vdr_c: Texture,
    tmp_c: Texture,
    pub dump: Buffer,
    dumping: Buffer,
}

impl Composer {
    pub fn new(device: &Device, w: usize, h: usize, h_pos: i32, v_pos: i32, two_layers: bool) -> Result<Composer, String> {
        let opts = metal::CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = device.new_library_with_source(COMPOSE_SHADER, &opts)?;
        let pipe = |name: &str| -> Result<ComputePipelineState, String> {
            let constants = metal::FunctionConstantValues::new();
            constants.set_constant_value_at_index(&two_layers as *const bool as *const c_void, metal::MTLDataType::Bool, 0);
            let f = lib.get_function(name, Some(constants))?;
            device.new_compute_pipeline_state_with_function(&f)
        };
        let rows: Vec<RowTap> = common::taps(h, h / 2, v_pos)
            .into_iter()
            .map(|(j0, j1, wv)| RowTap { j0: j0 as u32, j1: j1 as u32, wv })
            .collect();
        Ok(Composer {
            reshape_y: pipe("reshape_luma")?,
            reshape_c: pipe("reshape_chroma")?,
            color: pipe("color")?,
            chroma_down: pipe("chroma_down")?,
            rows: crate::shared(device, &rows),
            hw: common::horizontal_weights(w, h_pos)?,
            w,
            h,
            two_layers,
        })
    }

    pub fn slot(&self, device: &Device, dump: bool) -> ComposeSlot {
        let tex = |fmt: metal::MTLPixelFormat, w: usize, h: usize| {
            let d = metal::TextureDescriptor::new();
            d.set_pixel_format(fmt);
            d.set_width(w as u64);
            d.set_height(h as u64);
            d.set_storage_mode(metal::MTLStorageMode::Shared);
            d.set_usage(metal::MTLTextureUsage::ShaderRead | metal::MTLTextureUsage::ShaderWrite);
            device.new_texture(&d)
        };
        let buf = |n: usize| device.new_buffer(n.max(16) as u64, MTLResourceOptions::StorageModeShared);
        ComposeSlot {
            reshape: buf(RESHAPE_BYTES),
            residual: buf(std::mem::size_of::<Residual>()),
            consts: buf(32 * 4),
            vdr_y: tex(metal::MTLPixelFormat::R16Uint, self.w, self.h),
            vdr_c: tex(metal::MTLPixelFormat::RG16Uint, self.w / 2, self.h / 2),
            tmp_c: tex(metal::MTLPixelFormat::RG32Float, self.w, self.h),
            dump: buf(if dump { self.w * self.h * 3 * 4 } else { 16 }),
            dumping: buf(16),
        }
    }

    /// Checks what this composer supports and fills the slot's constants for one frame.
    pub fn load(&self, s: &ComposeSlot, d: &DoviFrame, dump: bool) -> Result<(), String> {
        if d.disable_residual == 0 && !self.two_layers {
            return Err("enhancement layer residual (FEL) is not supported without --el".into());
        }
        if d.disable_residual == 0 && (d.nlq_method != 0 || d.el_bit_depth != 10) {
            return Err(format!("residual method {}, enhancement layer bit depth {}", d.nlq_method, d.el_bit_depth));
        }
        if !(8..=16).contains(&d.vdr_bit_depth) {
            return Err(format!("VDR bit depth {}", d.vdr_bit_depth));
        }
        if d.bl_bit_depth != 10 {
            return Err(format!("BL bit depth {} (only 10 is supported)", d.bl_bit_depth));
        }
        for (k, c) in d.comp.iter().enumerate() {
            if !(2..=9).contains(&c.num_pivots) {
                return Err(format!("component {k}: {} pivots", c.num_pivots));
            }
            if k == 0 && c.idc[..(c.num_pivots - 1) as usize].iter().any(|&m| m != 0) {
                return Err("luma MMR mapping".into());
            }
        }
        unsafe {
            std::ptr::copy_nonoverlapping(d as *const DoviFrame as *const u8, s.reshape.contents() as *mut u8, RESHAPE_BYTES);
            std::ptr::write(s.residual.contents() as *mut Residual, Residual {
                slope: d.residual_slope,
                threshold: d.residual_threshold,
                limit: d.residual_limit,
                offset: d.residual_offset,
                el_bit_depth: d.el_bit_depth,
                coef_log2_denom: d.coef_log2_denom,
                enabled: (d.disable_residual == 0) as i32,
            });
        };
        // lms2rgb x rgb_to_lms in double, then to f32
        let lms2rgb = lms_to_rgb();
        let mut m = [0f64; 9];
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] = (0..3).map(|k| lms2rgb[r][k] * d.rgb_to_lms[k * 3 + c]).sum();
            }
        }
        let mut f = [0f32; 32];
        for i in 0..9 {
            f[i] = d.ycc_to_rgb[i] as f32;
            f[12 + i] = m[i] as f32;
        }
        for i in 0..3 {
            f[9 + i] = d.ycc_offset[i] as f32;
        }
        f[21..27].copy_from_slice(&self.hw);
        f[27] = 1.0 / (1u32 << d.vdr_bit_depth) as f32;
        unsafe {
            std::ptr::copy_nonoverlapping(f.as_ptr(), s.consts.contents() as *mut f32, 32);
            *(s.dumping.contents() as *mut u32) = dump as u32;
        }
        Ok(())
    }

    /// Encodes the composer stages into `cmd`: BL textures in, output (x420) textures written.
    pub fn encode(&self, cmd: &metal::CommandBufferRef, s: &ComposeSlot, bl: [&metal::TextureRef; 2],
                  el: Option<[&metal::TextureRef; 2]>, out: [&metal::TextureRef; 2]) {
        let grid = |w: usize, h: usize| MTLSize::new(w as u64, h as u64, 1);
        let tg = MTLSize::new(16, 16, 1);
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.reshape_y);
        enc.set_texture(0, Some(bl[0]));
        enc.set_texture(1, Some(&s.vdr_y));
        enc.set_buffer(0, Some(&s.reshape), 0);
        if let Some(planes) = el {
            enc.set_texture(2, Some(planes[0]));
            enc.set_buffer(1, Some(&s.residual), 0);
        }
        enc.dispatch_threads(grid(self.w, self.h), tg);
        enc.set_compute_pipeline_state(&self.reshape_c);
        enc.set_texture(0, Some(bl[0]));
        enc.set_texture(1, Some(bl[1]));
        enc.set_texture(2, Some(&s.vdr_c));
        enc.set_buffer(0, Some(&s.reshape), 0);
        if let Some(planes) = el {
            enc.set_texture(3, Some(planes[1]));
        }
        enc.dispatch_threads(grid(self.w / 2, self.h / 2), tg);
        enc.set_compute_pipeline_state(&self.color);
        enc.set_texture(0, Some(&s.vdr_y));
        enc.set_texture(1, Some(&s.vdr_c));
        enc.set_texture(2, Some(out[0]));
        enc.set_texture(3, Some(&s.tmp_c));
        enc.set_buffer(0, Some(&s.consts), 0);
        enc.set_buffer(1, Some(&self.rows), 0);
        enc.set_buffer(2, Some(&s.dump), 0);
        enc.set_buffer(3, Some(&s.dumping), 0);
        enc.dispatch_threads(grid(self.w, self.h), tg);
        enc.set_compute_pipeline_state(&self.chroma_down);
        enc.set_texture(0, Some(&s.tmp_c));
        enc.set_texture(1, Some(out[1]));
        enc.dispatch_threads(grid(self.w / 2, self.h / 2), tg);
        enc.end_encoding();
    }
}

fn texture_bytes(t: &metal::TextureRef, bpp: usize) -> Vec<u8> {
    let (w, h) = (t.width() as usize, t.height() as usize);
    let mut v = vec![0u8; w * h * bpp];
    t.get_bytes(v.as_mut_ptr() as *mut c_void, (w * bpp) as u64,
                metal::MTLRegion { origin: metal::MTLOrigin { x: 0, y: 0, z: 0 },
                                   size: MTLSize::new(w as u64, h as u64, 1) }, 0);
    v
}

/// HEVC prefix SEI NAL unit (Annex B, start code included) with one SEI message.
fn sei_nal(payload_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut rbsp = vec![payload_type];
    let mut n = payload.len();
    while n >= 255 {
        rbsp.push(255);
        n -= 255;
    }
    rbsp.push(n as u8);
    rbsp.extend_from_slice(payload);
    rbsp.push(0x80); // rbsp_trailing_bits
    let mut out = vec![0, 0, 0, 1, 39 << 1, 1]; // nal_unit_type 39 (prefix SEI), layer 0, tid 1
    let mut zeros = 0;
    for b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3); // emulation prevention
            zeros = 0;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    out
}

/// Mastering display colour volume (SEI 137): primaries G, B, R and white point in 0.00002,
/// luminance max and min in 0.0001 cd/m2. Content light level (SEI 144): MaxCLL, MaxFALL in cd/m2.
fn static_sei(mdcv: &[u32; 10], cll: &[u32; 2]) -> Vec<u8> {
    let mut m = vec![];
    for v in &mdcv[..8] {
        m.extend_from_slice(&(*v as u16).to_be_bytes());
    }
    m.extend_from_slice(&mdcv[8].to_be_bytes());
    m.extend_from_slice(&mdcv[9].to_be_bytes());
    let mut c = vec![];
    c.extend_from_slice(&(cll[0] as u16).to_be_bytes());
    c.extend_from_slice(&(cll[1] as u16).to_be_bytes());
    [sei_nal(137, &m), sei_nal(144, &c)].concat()
}

fn next_layer_frame(layer: &mut Source, n: usize, pts: i64, size: (usize, usize)) -> Result<(*mut c_void, *mut c_void), String> {
    let Some((buffer, Owner::Frame(frame), _)) = layer.next()? else {
        return Err(format!("frame {n}: the enhancement layer ended before the base layer"));
    };
    let layer_pts = unsafe { frame_pts(frame) };
    if layer_pts != pts {
        return Err(format!("frame {n}: enhancement layer pts {layer_pts}, base layer pts {pts}"));
    }
    let (mut fcc, mut ios, mut w, mut h) = (0u32, 0, 0usize, 0usize);
    unsafe { crate::pixbuf_info(buffer, &mut fcc, &mut ios, &mut w, &mut h) };
    let fourcc = String::from_utf8_lossy(&fcc.to_be_bytes()).to_string();
    if !(fourcc == "x420" || fourcc == "xf20") || ios == 0 || (2 * w, 2 * h) != size {
        return Err(format!("frame {n}: enhancement layer {fourcc:?} {w}x{h}, IOSurface {ios}: need 10 bits at half the base layer size"));
    }
    Ok((buffer, frame))
}

enum Sink {
    None,
    Vt(*mut c_void),
    Raw(std::fs::File),
}

/// One composed frame waiting for the GPU: its textures, the decoded frame and the output buffer.
struct Pending {
    slot: usize,
    index: usize,
    cmd: metal::CommandBuffer,
    textures: Vec<*mut c_void>,
    frame: *mut c_void,
    layer_frame: Option<*mut c_void>,
    pts: i64,
    out_pb: *mut c_void,
    out_tex: [*mut c_void; 2],
    meta: [i32; 3],
}

/// --analyse: statistics of the encoder's output while it encodes. Frames decoded by the second VideoToolbox
/// session (encode.m) arrive in decode order; their statistics run on the GPU with the same kernel as dvgpu stats
/// and are written to the file in frame (presentation) order.
struct Analysis {
    slots: Vec<Slot>,
    free: Vec<usize>,
    flight: std::collections::VecDeque<APending>,
    done: std::collections::BTreeMap<usize, Vec<u8>>,
    next: usize,
    popped: usize,
    out: std::io::BufWriter<std::fs::File>,
}

struct APending {
    slot: usize,
    idx: usize,
    cmd: metal::CommandBuffer,
    tex: [*mut c_void; 2],
    pb: *mut c_void,
}

impl Analysis {
    fn finish_one(&mut self, g: &Gpu, tl: &mut [[u64; 13]], timing: bool) -> Result<(), String> {
        let a = self.flight.pop_front().unwrap();
        a.cmd.wait_until_completed();
        if a.cmd.status() != metal::MTLCommandBufferStatus::Completed {
            return Err(format!("analysis of frame {}: command buffer failed: {:?}", a.idx, a.cmd.status()));
        }
        if timing {
            unsafe { cmdbuf_gpu_times(a.cmd.as_ptr() as *mut c_void, &mut tl[a.idx][11], &mut tl[a.idx][12]) };
        }
        let mut rec = Vec::with_capacity(32 * 1024);
        g.record(&self.slots[a.slot], &[-1, -1, -1], &mut rec).map_err(|e| e.to_string())?;
        for t in a.tex {
            unsafe { crate::cf_release(t) };
        }
        unsafe { crate::cf_release(a.pb) };
        self.free.push(a.slot);
        if self.done.insert(a.idx, rec).is_some() {
            return Err(format!("analysis: frame {} decoded twice", a.idx));
        }
        while let Some(r) = self.done.remove(&self.next) {
            self.out.write_all(&r).map_err(|e| e.to_string())?;
            self.next += 1;
        }
        Ok(())
    }

    /// Takes every decoded frame that is ready (wait: until the decoder has delivered all) and starts its statistics.
    fn pump(&mut self, g: &Gpu, cache: *mut c_void, enc: *mut c_void, n_frames: usize, wait: bool,
            tl: &mut [[u64; 13]], timing: bool) -> Result<(), String> {
        loop {
            let (mut pb, mut idx) = (std::ptr::null_mut(), 0i64);
            let r = unsafe { enc_dec_pop(enc, &mut pb, &mut idx, wait as i32) };
            if r < 0 {
                return Err(format!("analysis decoder error {r}"));
            }
            if r == 0 {
                return Ok(());
            }
            self.popped += 1;
            let idx = idx as usize;
            if idx >= n_frames {
                return Err(format!("analysis: decoded frame index {idx} >= {n_frames} composed"));
            }
            if timing {
                tl[idx][10] = unsafe { now_ns() };
            }
            let (mut fcc, mut ios, mut w, mut h) = (0u32, 0, 0usize, 0usize);
            unsafe { crate::pixbuf_info(pb, &mut fcc, &mut ios, &mut w, &mut h) };
            if fcc != crate::X420 || ios == 0 {
                return Err(format!("analysis: decoded frame {idx} is not IOSurface 'x420'"));
            }
            if self.free.is_empty() {
                self.finish_one(g, tl, timing)?;
            }
            let slot = self.free.pop().unwrap();
            let mut tex = [std::ptr::null_mut(); 2];
            let mut mt = [std::ptr::null_mut(); 2];
            for (plane, fmt) in [(0usize, metal::MTLPixelFormat::R16Uint), (1, metal::MTLPixelFormat::RG16Uint)] {
                tex[plane] = unsafe { crate::texcache_plane(cache, pb, plane, fmt as u64, &mut mt[plane]) };
                if tex[plane].is_null() {
                    return Err(format!("analysis: no Metal texture for frame {idx} plane {plane}"));
                }
            }
            let r = |p: *mut c_void| unsafe { metal::TextureRef::from_ptr(p as *mut _) };
            let cmd = g.queue.new_command_buffer().to_owned();
            g.encode_stats(&cmd, &self.slots[slot], r(mt[0]), r(mt[1]));
            cmd.commit();
            self.flight.push_back(APending { slot, idx, cmd, tex, pb });
        }
    }
}

struct Options {
    chroma: (i32, i32),
    input: String,
    two_layers: bool,
    with_y: bool,
    dump_frames: Vec<usize>,
    dump_dir: Option<PathBuf>,
    dump_out_only: bool,
    encode: Option<String>,
    encoder: String,
    bitrate: Option<f64>,
    quality: f64,
    key_s: f64,
    mdcv: Option<[u32; 10]>,
    cll: Option<[u32; 2]>,
    timeline: Option<PathBuf>,
    prerender: usize,
    analyse: Option<PathBuf>,
    samples: Option<PathBuf>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        chroma: (-1, -1), input: String::new(), two_layers: false, with_y: false, dump_frames: vec![], dump_dir: None, dump_out_only: false,
        encode: None,
        encoder: "vt-quality".into(), bitrate: None, quality: 0.0, key_s: 2.0, mdcv: None, cll: None, timeline: None,
        prerender: 0, analyse: None, samples: None,
    };
    let num = |s: &String| s.parse::<f64>().map_err(|e| format!("{s}: {e}"));
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let take = |k: usize| -> Result<&[String], String> {
            args.get(i + 1..i + 1 + k).ok_or(format!("{a} needs {k} value(s)"))
        };
        let used = match a {
            "--chroma" => {
                let v = take(2)?;
                o.chroma = (num(&v[0])? as i32, num(&v[1])? as i32);
                2
            }
            "--input" => {
                o.input = take(1)?[0].clone();
                1
            }
            "--el" => {
                o.two_layers = true;
                0
            }
            "--y" => {
                o.with_y = true;
                0
            }
            "--dump" => {
                let v = take(2)?;
                o.dump_frames = v[0].split(',').map(|s| s.parse().map_err(|e| format!("{s}: {e}"))).collect::<Result<_, _>>()?;
                o.dump_dir = Some(PathBuf::from(&v[1]));
                2
            }
            "--dump-out-only" => {
                o.dump_out_only = true;
                0
            }
            "--encode" => {
                o.encode = Some(take(1)?[0].clone());
                1
            }
            "--timeline" => {
                o.timeline = Some(PathBuf::from(&take(1)?[0]));
                1
            }
            "--prerender" => {
                o.prerender = num(&take(1)?[0])? as usize;
                1
            }
            "--analyse" => {
                o.analyse = Some(PathBuf::from(&take(1)?[0]));
                1
            }
            "--samples" => {
                o.samples = Some(PathBuf::from(&take(1)?[0]));
                1
            }
            "--encoder" => {
                o.encoder = take(1)?[0].clone();
                1
            }
            "--bitrate" => {
                o.bitrate = Some(num(&take(1)?[0])? * 1e6);
                1
            }
            "--quality" => {
                o.quality = num(&take(1)?[0])?;
                1
            }
            "--keyint" => {
                o.key_s = num(&take(1)?[0])?;
                1
            }
            "--mdcv" => {
                let v = take(10)?;
                let mut m = [0u32; 10];
                for (k, x) in v.iter().enumerate() {
                    m[k] = num(x)? as u32;
                }
                o.mdcv = Some(m);
                10
            }
            "--cll" => {
                let v = take(2)?;
                o.cll = Some([num(&v[0])? as u32, num(&v[1])? as u32]);
                2
            }
            _ => return Err(format!("unknown argument {a}")),
        };
        i += used + 1;
    }
    if o.chroma.0 < 0 || o.input.is_empty() {
        return Err("--chroma H V and --input FILE are required".into());
    }
    if !["vt-quality", "vt-speed", "x265"].contains(&o.encoder.as_str()) {
        return Err(format!("--encoder {}: vt-quality, vt-speed or x265", o.encoder));
    }
    if o.analyse.is_some() && (o.encode.is_none() || o.encoder == "x265" || o.prerender > 0) {
        return Err("--analyse FILE needs --encode with a VideoToolbox encoder (not with --prerender)".into());
    }
    if o.prerender > 0 && (o.encode.is_none() || o.encoder == "x265") {
        return Err("--prerender N needs --encode with a VideoToolbox encoder".into());
    }
    if o.encode.is_some() && o.encoder != "x265" && (o.mdcv.is_none() || o.cll.is_none()) {
        return Err("--encode with VideoToolbox needs --mdcv (10 values) and --cll (2 values)".into());
    }
    Ok(o)
}

/// usage: dvgpu compose --chroma H V --input FILE [--y] [--dump K,K.. DIR [--dump-out-only]]
///        [--encode OUT [--encoder vt-quality|vt-speed|x265] [--bitrate MBIT | --quality Q] [--keyint S]
///         --mdcv Gx Gy Bx By Rx Ry Wx Wy Lmax Lmin --cll MAXCLL MAXFALL]
/// With x265, OUT receives raw yuv420p10le frames (a FIFO read by the encoder).
/// --analyse FILE: the encoder's samples are decoded by a second VideoToolbox session while it encodes; FILE gets
/// one statistics record per output frame (side data -1, -1, -1), in frame order. --samples FILE: one line per
/// encoder sample in file order: position, source frame index, pts, sync.
/// stdout: one statistics record per composed frame (as dvgpu stats; side data = the source frame's
/// DV L1 max_pq, L1 avg_pq (-1 if absent) and scene_refresh_flag, as FFmpeg parsed them).
/// stderr: a final line "dvgpu compose: N frames, F fps, encoder in/out/dropped/sync ..." for the caller.
pub fn run_compose(args: &[String]) -> Result<(), String> {
    let o = parse(args)?;
    let (h_pos, v_pos) = o.chroma;
    let dec = crate::open_decoder(&o.input)?;
    let mut info = [0i64; 5]; // time base num, den; average frame rate num, den; bit rate
    unsafe { dec_info(dec, info.as_mut_ptr()) };
    let mut source = Source::Decoder(dec);
    let mut layer = if o.two_layers { Some(Source::Decoder(crate::open_layer(&o.input, true)?)) } else { None };
    let device = Device::system_default().ok_or("no Metal device")?;
    let cache = unsafe { crate::texcache_create(device.as_ptr() as *mut c_void) };
    let mut out = std::io::BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
    let (mut comp, mut stats): (Option<Composer>, Option<Gpu>) = (None, None);
    let (mut cslots, mut sslots, mut free): (Vec<ComposeSlot>, Vec<Slot>, Vec<usize>) = (vec![], vec![], vec![]);
    let mut flight: std::collections::VecDeque<Pending> = Default::default();
    let mut sink = Sink::None;
    let (mut n, t0) = (0usize, Instant::now());
    let dumping = |k: usize| o.dump_frames.contains(&k);
    // the encoder's clock: the stream time base, as a CMTime timescale
    let (tb_num, tb_den) = (info[0].max(1), info[1].max(1));
    if tb_num != 1 && o.encode.is_some() {
        return Err(format!("time base {tb_num}/{tb_den}: only 1/N maps onto a CMTime timescale"));
    }

    // --timeline: per frame [decode start, decode end, slot wait start, slot wait end, commit, GPU start, GPU end,
    // completion seen, encode call start, encode call end], host ns; encoder outputs come from encode.m's log.
    let mut tl: Vec<[u64; 13]> = vec![]; // [10..13]: analysis decode popped, analysis GPU start, end
    let timing = o.timeline.is_some();
    let mut analysis: Option<Analysis> = None;
    let mut kept: Vec<(i64, *mut c_void)> = vec![]; // --prerender: composed frames held for the encoder benchmark
    let finish = |p: Pending, comp: &Composer, cslots: &[ComposeSlot], stats: &Gpu, sslots: &[Slot], sink: &mut Sink,
                  out: &mut std::io::BufWriter<_>, tl: &mut Vec<[u64; 13]>, kept: &mut Vec<(i64, *mut c_void)>|
                  -> Result<usize, String> {
        p.cmd.wait_until_completed();
        if o.timeline.is_some() {
            let t = &mut tl[p.index];
            t[7] = unsafe { now_ns() };
            unsafe { cmdbuf_gpu_times(p.cmd.as_ptr() as *mut c_void, &mut t[5], &mut t[6]) };
        }
        if p.cmd.status() != metal::MTLCommandBufferStatus::Completed {
            return Err(format!("frame {}: command buffer failed: {:?}", p.index, p.cmd.status()));
        }
        stats.record(&sslots[p.slot], &p.meta, out).map_err(|e| e.to_string())?;
        if dumping(p.index) {
            let dir = o.dump_dir.as_ref().unwrap();
            let s = &cslots[p.slot];
            let write = |name: &str, bytes: &[u8]| std::fs::write(dir.join(format!("f{}_{name}", p.index)), bytes);
            if !o.dump_out_only {
                write("vdr_y.u16", &texture_bytes(&s.vdr_y, 2)).map_err(|e| e.to_string())?;
                write("vdr_c.u16", &texture_bytes(&s.vdr_c, 4)).map_err(|e| e.to_string())?;
                let rgb = unsafe { std::slice::from_raw_parts(s.dump.contents() as *const u8, comp.w * comp.h * 12) };
                write("rgb.f32", rgb).map_err(|e| e.to_string())?;
            }
            let r = |t: *mut c_void| unsafe { metal::TextureRef::from_ptr(t as *mut _) };
            write("out_y.u16", &texture_bytes(r(p.out_tex[0]), 2)).map_err(|e| e.to_string())?;
            write("out_c.u16", &texture_bytes(r(p.out_tex[1]), 4)).map_err(|e| e.to_string())?;
        }
        for t in &p.textures {
            unsafe { crate::cf_release(*t) };
        }
        if let Some(f) = p.layer_frame {
            unsafe { crate::frame_free(f) };
        }
        match sink {
            Sink::Vt(_) if o.prerender > 0 => {
                kept.push((p.pts, p.out_pb));
                unsafe { crate::frame_free(p.frame) };
                return Ok(p.slot);
            }
            Sink::Vt(e) => {
                let t0 = unsafe { now_ns() };
                let st = unsafe { enc_frame(*e, p.out_pb, p.pts, tb_den as i32, p.index as i64) };
                if o.timeline.is_some() {
                    tl[p.index][8] = t0;
                    tl[p.index][9] = unsafe { now_ns() };
                }
                if st != 0 {
                    return Err(format!("frame {}: VTCompressionSessionEncodeFrame {st}", p.index));
                }
            }
            Sink::Raw(f) => {
                use std::os::fd::AsRawFd;
                if unsafe { pixbuf_write_yuv420p10(p.out_pb, f.as_raw_fd()) } != 0 {
                    return Err(format!("frame {}: writing raw frame failed", p.index));
                }
            }
            Sink::None => {}
        }
        unsafe {
            crate::frame_free(p.frame);
            crate::cf_release(p.out_pb);
        }
        Ok(p.slot)
    };

    loop {
        if o.prerender > 0 && n == o.prerender {
            break;
        }
        let t_dec0 = unsafe { now_ns() };
        let Some((pb, owner, _)) = source.next()? else { break };
        if o.timeline.is_some() {
            tl.push([0; 13]);
            tl[n][0] = t_dec0;
            tl[n][1] = unsafe { now_ns() };
        }
        let frame = match owner {
            Owner::Frame(f) => f,
            Owner::PixelBuffer(_) => unreachable!(),
        };
        let mut dovi: DoviFrame = unsafe { std::mem::zeroed() };
        if unsafe { frame_dovi(frame, &mut dovi) } == 0 {
            return Err(format!("frame {n}: no Dolby Vision metadata"));
        }
        let pts = unsafe { frame_pts(frame) };
        let (mut fcc, mut ios, mut w, mut h) = (0u32, 0, 0usize, 0usize);
        unsafe { crate::pixbuf_info(pb, &mut fcc, &mut ios, &mut w, &mut h) };
        let fourcc = String::from_utf8_lossy(&fcc.to_be_bytes()).to_string();
        if !(fourcc == "x420" || fourcc == "xf20") || ios == 0 {
            return Err(format!("frame {n}: pixel format {fourcc:?}, IOSurface {ios}: need IOSurface 'x420'/'xf20'"));
        }
        let layer_frame = match layer.as_mut() {
            Some(l) => Some(next_layer_frame(l, n, pts, (w, h))?),
            None => None,
        };
        if comp.is_none() {
            let c = Composer::new(&device, w, h, h_pos, v_pos, o.two_layers)?;
            let g = Gpu::new(&device, w, h, 0, 128, o.with_y)?; // the composed frame is left-sited
            let dump_rgb = !o.dump_frames.is_empty() && !o.dump_out_only;
            cslots = (0..crate::IN_FLIGHT).map(|_| c.slot(&device, dump_rgb)).collect();
            sslots = (0..crate::IN_FLIGHT).map(|_| g.slot(&device)).collect();
            if let Some(path) = &o.analyse {
                analysis = Some(Analysis {
                    slots: (0..crate::IN_FLIGHT).map(|_| g.slot(&device)).collect(),
                    free: (0..crate::IN_FLIGHT).collect(),
                    flight: Default::default(),
                    done: Default::default(),
                    next: 0,
                    popped: 0,
                    out: std::io::BufWriter::with_capacity(
                        1 << 20, std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?),
                });
            }
            free = (0..crate::IN_FLIGHT).collect();
            comp = Some(c);
            stats = Some(g);
            if let Some(path) = &o.encode {
                sink = if o.encoder == "x265" {
                    Sink::Raw(std::fs::OpenOptions::new().write(true).open(path).map_err(|e| format!("{path}: {e}"))?)
                } else {
                    let fps = if info[2] > 0 && info[3] > 0 { info[2] as f64 / info[3] as f64 } else { 30.0 };
                    let bitrate = o.bitrate.unwrap_or(if o.quality > 0.0 { 0.0 } else { info[4] as f64 });
                    if bitrate <= 0.0 && o.quality <= 0.0 {
                        return Err("source bit rate unknown: give --bitrate or --quality".into());
                    }
                    let sei = static_sei(o.mdcv.as_ref().unwrap(), o.cll.as_ref().unwrap());
                    let cpath = CString::new(path.as_str()).unwrap();
                    let mut err = [0 as c_char; 256];
                    let e = unsafe {
                        enc_open(cpath.as_ptr(), w as i32, h as i32, fps, (o.encoder == "vt-speed") as i32, bitrate, o.quality,
                                 o.key_s, sei.as_ptr(), sei.len(), o.analyse.is_some() as i32, err.as_mut_ptr(), 256)
                    };
                    if e.is_null() {
                        return Err(unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned());
                    }
                    eprintln!("dvgpu compose: VideoToolbox HEVC Main10, {}, {:.3} fps, {}",
                              o.encoder, fps, if bitrate > 0.0 { format!("{:.2} Mbit/s", bitrate / 1e6) } else { format!("quality {}", o.quality) });
                    Sink::Vt(e)
                };
            }
        }
        let (c, g) = (comp.as_ref().unwrap(), stats.as_ref().unwrap());
        if (w, h) != (c.w, c.h) {
            return Err(format!("frame {n}: size changed to {w}x{h}"));
        }
        if o.timeline.is_some() {
            tl[n][2] = unsafe { now_ns() };
        }
        if free.is_empty() {
            let p = flight.pop_front().unwrap();
            free.push(finish(p, c, &cslots, g, &sslots, &mut sink, &mut out, &mut tl, &mut kept)?);
            unsafe { crate::texcache_flush(cache) };
        }
        if o.timeline.is_some() {
            tl[n][3] = unsafe { now_ns() };
        }
        let slot = free.pop().unwrap();
        c.load(&cslots[slot], &dovi, dumping(n) && !o.dump_out_only)?;
        let out_pb = match &sink {
            Sink::Vt(e) => unsafe { enc_pixbuf(*e) },
            _ => unsafe { pixbuf_create(w, h) },
        };
        if out_pb.is_null() {
            return Err("output CVPixelBuffer".into());
        }
        let mut textures = vec![];
        let mut tex = |pbuf: *mut c_void, plane: usize, fmt: metal::MTLPixelFormat| -> Result<*mut c_void, String> {
            let mut t = std::ptr::null_mut();
            let cvt = unsafe { crate::texcache_plane(cache, pbuf, plane, fmt as u64, &mut t) };
            if cvt.is_null() {
                return Err(format!("frame {n}: no Metal texture for plane {plane}"));
            }
            textures.push(cvt);
            Ok(t)
        };
        let bl = [tex(pb, 0, metal::MTLPixelFormat::R16Uint)?, tex(pb, 1, metal::MTLPixelFormat::RG16Uint)?];
        let el = match layer_frame {
            Some((buffer, _)) => Some([tex(buffer, 0, metal::MTLPixelFormat::R16Uint)?, tex(buffer, 1, metal::MTLPixelFormat::RG16Uint)?]),
            None => None,
        };
        let ot = [tex(out_pb, 0, metal::MTLPixelFormat::R16Uint)?, tex(out_pb, 1, metal::MTLPixelFormat::RG16Uint)?];
        let r = |p: *mut c_void| unsafe { metal::TextureRef::from_ptr(p as *mut _) };
        let cmd = g.queue.new_command_buffer().to_owned();
        c.encode(&cmd, &cslots[slot], [r(bl[0]), r(bl[1])], el.map(|e| [r(e[0]), r(e[1])]), [r(ot[0]), r(ot[1])]);
        g.encode_stats(&cmd, &sslots[slot], r(ot[0]), r(ot[1]));
        cmd.commit();
        if o.timeline.is_some() {
            tl[n][4] = unsafe { now_ns() };
        }
        flight.push_back(Pending { slot, index: n, cmd, textures, frame, layer_frame: layer_frame.map(|l| l.1), pts, out_pb, out_tex: ot,
                                 meta: [dovi.l1[1], dovi.l1[2], dovi.scene_refresh] });
        n += 1;
        if let (Some(an), Sink::Vt(e)) = (analysis.as_mut(), &sink) {
            an.pump(g, cache, *e, n, false, &mut tl, timing)?;
        }
    }
    if let (Some(c), Some(g)) = (comp.as_ref(), stats.as_ref()) {
        while let Some(p) = flight.pop_front() {
            finish(p, c, &cslots, g, &sslots, &mut sink, &mut out, &mut tl, &mut kept)?;
        }
    }
    let t_loop = t0.elapsed().as_secs_f64();
    // --prerender: the encoder alone, fed as fast as it accepts frames that are already in memory
    let mut bench = None;
    if let Sink::Vt(e) = sink {
        if o.prerender > 0 {
            let t_b = unsafe { now_ns() };
            for (i, (pts, pb)) in kept.iter().enumerate() {
                let t0 = unsafe { now_ns() };
                let st = unsafe { enc_frame(e, *pb, *pts, tb_den as i32, i as i64) };
                if o.timeline.is_some() {
                    tl[i][8] = t0;
                    tl[i][9] = unsafe { now_ns() };
                }
                if st != 0 {
                    return Err(format!("prerender frame {i}: VTCompressionSessionEncodeFrame {st}"));
                }
            }
            let mut counts = [0i64; 4];
            let st = unsafe { enc_finish(e, counts.as_mut_ptr()) };
            let dt = (unsafe { now_ns() } - t_b) as f64 / 1e9;
            if st != 0 {
                return Err(format!("VideoToolbox encoder error {st}"));
            }
            bench = Some((kept.len(), dt));
            for (_, pb) in kept.drain(..) {
                unsafe { crate::cf_release(pb) };
            }
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    let mut summary = String::new();
    let mut summary_an = String::new();
    if let Sink::Vt(e) = sink {
        let mut counts = [0i64; 4];
        let st = unsafe { enc_finish(e, counts.as_mut_ptr()) };
        if let (Some(an), Some(g)) = (analysis.as_mut(), stats.as_ref()) {
            let mut dc = [0i64; 2];
            let dst = unsafe { enc_dec_finish(e, dc.as_mut_ptr()) };
            if dst != 0 {
                return Err(format!("analysis decoder error {dst}"));
            }
            an.pump(g, cache, e, n, true, &mut tl, timing)?;
            while !an.flight.is_empty() {
                an.finish_one(g, &mut tl, timing)?;
            }
            an.out.flush().map_err(|e| e.to_string())?;
            if dc[0] != n as i64 || dc[1] != n as i64 || an.popped != n || an.next != n || !an.done.is_empty() {
                return Err(format!("analysis lost frames: {n} composed, decode calls {}, decoded {}, analysed {}, written {}",
                                   dc[0], dc[1], an.popped, an.next));
            }
            summary_an = format!(", analysed {n} decoded frames of the output");
        }
        if let Some(path) = &o.samples {
            // the encoder's samples in output (= file) order: position, source frame index, pts, sync
            let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
            for i in 0..unsafe { enc_log_count(e) } {
                let (mut idx, mut t, mut pts, mut sync) = (0i64, 0u64, 0i64, 0i32);
                unsafe { enc_log_get(e, i, &mut idx, &mut t, &mut pts, &mut sync) };
                writeln!(f, "{i} {idx} {pts} {sync}").map_err(|e| e.to_string())?;
            }
        }
        if let Some(path) = &o.timeline {
            // frame, decode start/end, slot wait start/end, commit, GPU start/end, completion, encode call start/end,
            // encoder output time, output position (decode order), sync; ns relative to the first decode start
            let base = tl.first().map(|t| t[0]).unwrap_or(0);
            let mut outs = vec![(0u64, -1i64, 0i32); tl.len()];
            for i in 0..unsafe { enc_log_count(e) } {
                let (mut idx, mut t, mut pts, mut sync) = (0i64, 0u64, 0i64, 0i32);
                unsafe { enc_log_get(e, i, &mut idx, &mut t, &mut pts, &mut sync) };
                if (idx as usize) < outs.len() {
                    outs[idx as usize] = (t, i as i64, sync);
                }
            }
            let rel = |v: u64| if v == 0 { -1 } else { v as i64 - base as i64 };
            let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
            writeln!(f, "frame,dec0,dec1,wait0,wait1,commit,gpu0,gpu1,done,enc0,enc1,out,out_pos,sync,aout,agpu0,agpu1")
                .map_err(|e| e.to_string())?;
            for (k, t) in tl.iter().enumerate() {
                let cols: Vec<String> = t[..10].iter().map(|&v| rel(v).to_string()).collect();
                writeln!(f, "{k},{},{},{},{},{},{},{}", cols.join(","), rel(outs[k].0), outs[k].1, outs[k].2, rel(t[10]),
                         rel(t[11]), rel(t[12])).map_err(|e| e.to_string())?;
            }
        }
        unsafe { enc_close(e) };
        if st != 0 {
            return Err(format!("VideoToolbox encoder error {st}"));
        }
        summary = format!(", encoder in {} out {} dropped {} sync {}", counts[0], counts[1], counts[2], counts[3]);
        if counts[0] != n as i64 || counts[1] != n as i64 || counts[2] != 0 {
            return Err(format!("encoder lost frames: {n} composed{summary}"));
        }
    }
    drop(sink);
    if let Some(l) = layer.as_mut() {
        if o.prerender == 0 && l.next()?.is_some() {
            return Err(format!("enhancement layer has more frames than the base layer ({n})"));
        }
    }
    for s in [Some(source), layer].into_iter().flatten() {
        if let Source::Decoder(d) = s {
            unsafe { crate::dec_close(d) };
        }
    }
    if let Some((k, dt)) = bench {
        eprintln!("dvgpu compose: prerender: {k} composed frames held in memory ({:.1} s to compose), encoder alone \
                   {k} frames in {dt:.3} s = {:.2} fps", t_loop, k as f64 / dt);
    }
    eprintln!("dvgpu compose: {n} frames, {:.1} fps{summary}{summary_an}", n as f64 / t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_undoes_the_matrix() {
        let m = product(&HUNT_POINTER_ESTEVEZ, &bt2020_to_xyz());
        let identity = product(&lms_to_rgb(), &m);
        for r in 0..3 {
            for c in 0..3 {
                assert!((identity[r][c] - f64::from(r == c)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn luminance_row_is_bt2020() {
        for (got, want) in bt2020_to_xyz()[1].iter().zip([0.2627, 0.6780, 0.0593]) {
            assert!((got - want).abs() < 5e-5);
        }
    }

    #[test]
    fn equal_cone_responses_are_neutral() {
        for row in lms_to_rgb() {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 5e-4);
        }
    }
}
