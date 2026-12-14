//! dvgpu: HDR10+ statistics on the GPU without the frame leaving video memory.
//!
//! libavcodec decodes with VideoToolbox (same decoder and frame order as the ffmpeg CLI used by
//! the calibration); each frame is an IOSurface-backed 'x420' CVPixelBuffer, wrapped as two Metal
//! textures (R16Uint luma, RG16Uint chroma) without copying. A compute shader does the
//! per-pixel work (definitions in common.rs, explicit FMAs, fast math off). Only numbers leave the GPU: per frame a 4096-bin PQ(maxRGB) histogram, the sums,
//! per-channel maxima and, with --y, the PQ(Y) histogram. Up to 3 frames are in flight.
//! Each record also carries the frame's own side data (HDR10+ slot fields, DV scene_refresh_flag),
//! so decoding the index stream gives the calibration in the same pass.
//!
//! usage: dvgpu stats --chroma H V [--y] (--input FILE | --raw W H FILE)  > records
//!        dvgpu probe FILE
//! Record (little endian): 4096 u32 hist, f64 sum_lin, u64 sum_code, 3 u32 max codes,
//! u32 max Y (f32 bits), 3 i32 side data (HDR10+ maxscl[0], average_maxrgb as coded, DV
//! scene_refresh_flag; -1 = absent, always for --raw), [4096 u32 Y hist].
mod common;
mod compose;

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::io::{Read, Write};
use std::time::Instant;

use metal::foreign_types::{ForeignType, ForeignTypeRef};
use metal::{Buffer, CommandBuffer, ComputePipelineState, Device, MTLResourceOptions, MTLSize};

extern "C" {
    fn dec_open(path: *const c_char, enhancement_layer: c_int, err: *mut c_char, errlen: c_int) -> *mut c_void;
    fn remux_video_with_insertions(source: *const c_char, insertions: *const c_char, destination: *const c_char,
                                   packets: *mut i64, err: *mut c_char, errlen: c_int) -> c_int;
    fn dec_next(d: *mut c_void, status: *mut c_int) -> *mut c_void;
    fn dec_close(d: *mut c_void);
    fn dec_bad_packets(d: *mut c_void) -> c_int;
    fn frame_free(f: *mut c_void);
    fn frame_pixbuf(f: *mut c_void) -> *mut c_void;
    fn frame_meta(f: *mut c_void, m: *mut i32);
    fn pixbuf_info(pb: *mut c_void, fourcc: *mut u32, iosurface: *mut c_int, w: *mut usize, h: *mut usize);
    fn texcache_create(device: *mut c_void) -> *mut c_void;
    fn texcache_plane(cache: *mut c_void, pb: *mut c_void, plane: usize, fmt: u64, tex: *mut *mut c_void) -> *mut c_void;
    fn texcache_flush(cache: *mut c_void);
    fn cf_release(p: *mut c_void);
    fn pixbuf_from_yuv420p10(y: *const u16, u: *const u16, v: *const u16, w: usize, h: usize) -> *mut c_void;
}

const TG: u64 = 256; // threads per group; must match the shader
const PXT: u32 = 32; // pixels per thread: 256 * 32 = 8192 < 65536 per 16-bit counter
const IN_FLIGHT: usize = 3;
const X420: u32 = u32::from_be_bytes(*b"x420");

const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct RowTap { uint j0; uint j1; float wv; };
#define TG 256u

// float-float (TwoSum) accumulation: sums of f32 terms without doubles, ~2^-44 relative.
inline float2 two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}
inline float2 ff_add(float2 x, float y) {
    float2 t = two_sum(x.x, y);
    t.y += x.y;
    return two_sum(t.x, t.y);
}
inline float2 ff_add2(float2 x, float2 y) {
    float2 t = two_sum(x.x, y.x);
    t.y += x.y + y.y;
    return two_sum(t.x, t.y);
}

// P: w, h, segs, pixels per thread, with_y, Y key shift, threads in use.
// F: 1/876, 1/896, 2(1-Kr), 2(1-Kb), -Kr, -Kb, 1/Kg, even taps (3), odd taps (3), Y weights (3).
kernel void stats(texture2d<ushort, access::read> luma [[texture(0)]],
                  texture2d<ushort, access::read> chroma [[texture(1)]],
                  constant uint *P [[buffer(0)]],
                  constant float *F [[buffer(1)]],
                  const device RowTap *rows [[buffer(2)]],
                  const device float *nits [[buffer(3)]],
                  const device ushort *ylut [[buffer(4)]],
                  const device float *yedges [[buffer(5)]],
                  device atomic_uint *hist [[buffer(6)]],
                  device atomic_uint *histy [[buffer(7)]],
                  device atomic_uint *maxes [[buffer(8)]],
                  device float4 *partial [[buffer(9)]],
                  uint tid [[thread_position_in_grid]],
                  uint lid [[thread_index_in_threadgroup]],
                  uint gid [[threadgroup_position_in_grid]])
{
    threadgroup atomic_uint th[2048];  // two 16-bit counters per word
    threadgroup atomic_uint ty[2048];
    threadgroup float2 tsum[TG];
    threadgroup uint tcode[TG];
    for (uint i = lid; i < 2048; i += TG) {
        atomic_store_explicit(&th[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&ty[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint w = P[0], segs = P[2], pxt = P[3], with_y = P[4], kshift = P[5], total = P[6];
    const uint cw = w / 2;
    float2 acc = float2(0.0f);
    uint codes = 0, mr = 0, mg = 0, mb = 0, ymaxb = 0;
    if (tid < total) {
        const uint y = tid / segs, s = tid % segs;
        const RowTap rt = rows[y];
        for (uint k = 0; k < pxt; k++) {
            const uint x = s + k * segs;  // strided: neighbouring threads read neighbouring pixels
            if (x >= w) break;
            const uint i = x >> 1;
            const bool odd = (x & 1u) != 0;
            const float k0 = odd ? F[10] : F[7], k1 = odd ? F[11] : F[8], k2 = odd ? F[12] : F[9];
            const uint cols[3] = { i == 0 ? 0 : i - 1, i, min(i + 1, cw - 1) };
            float2 v[3];
            for (uint t = 0; t < 3; t++) {  // vertical blend of the two chroma rows
                const float2 a = float2(chroma.read(uint2(cols[t], rt.j0)).rg >> 6);
                const float2 b = float2(chroma.read(uint2(cols[t], rt.j1)).rg >> 6);
                v[t] = fma(float2(rt.wv), b - a, a);
            }
            const float2 c = fma(float2(k2), v[2], fma(float2(k1), v[1], float2(k0) * v[0]));
            const float yn = (float((luma.read(uint2(x, y)).r >> 6) & 0x3ffu) - 64.0f) * F[0];
            const float cbn = (c.x - 512.0f) * F[1];
            const float crn = (c.y - 512.0f) * F[1];
            float r = fma(F[2], crn, yn);
            float b = fma(F[3], cbn, yn);
            const float g = clamp(fma(F[5], b, fma(F[4], r, yn)) * F[6], 0.0f, 1.0f);  // unclipped R, B
            r = clamp(r, 0.0f, 1.0f);
            b = clamp(b, 0.0f, 1.0f);
            const uint qr = uint(fma(r, 65535.0f, 0.5f));
            const uint qg = uint(fma(g, 65535.0f, 0.5f));
            const uint qb = uint(fma(b, 65535.0f, 0.5f));
            const uint qm = max(qr, max(qg, qb));
            const uint bin = uint(fma(max(r, max(g, b)), 4095.0f, 0.5f));
            atomic_fetch_add_explicit(&th[bin >> 1], 1u << ((bin & 1u) * 16u), memory_order_relaxed);
            mr = max(mr, qr);
            mg = max(mg, qg);
            mb = max(mb, qb);
            codes += qm;
            acc = ff_add(acc, nits[qm]);
            if (with_y) {
                const float l = min(fma(F[15], nits[qb], fma(F[14], nits[qg], F[13] * nits[qr])), 10000.0f);
                uint yb = ylut[as_type<uint>(l) >> kshift];
                yb += (l >= yedges[yb]) ? 1u : 0u;
                atomic_fetch_add_explicit(&ty[yb >> 1], 1u << ((yb & 1u) * 16u), memory_order_relaxed);
                ymaxb = max(ymaxb, as_type<uint>(l));  // l >= 0: bit order = value order
            }
        }
    }
    mr = simd_max(mr);
    mg = simd_max(mg);
    mb = simd_max(mb);
    ymaxb = simd_max(ymaxb);
    if (simd_is_first()) {
        atomic_fetch_max_explicit(&maxes[0], mr, memory_order_relaxed);
        atomic_fetch_max_explicit(&maxes[1], mg, memory_order_relaxed);
        atomic_fetch_max_explicit(&maxes[2], mb, memory_order_relaxed);
        atomic_fetch_max_explicit(&maxes[3], ymaxb, memory_order_relaxed);
    }
    tsum[lid] = acc;
    tcode[lid] = codes;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < 2048; i += TG) {  // merge the group's histograms into the frame's
        const uint vh = atomic_load_explicit(&th[i], memory_order_relaxed);
        if (vh & 0xffffu) atomic_fetch_add_explicit(&hist[2 * i], vh & 0xffffu, memory_order_relaxed);
        if (vh >> 16) atomic_fetch_add_explicit(&hist[2 * i + 1], vh >> 16, memory_order_relaxed);
        if (with_y) {
            const uint vy = atomic_load_explicit(&ty[i], memory_order_relaxed);
            if (vy & 0xffffu) atomic_fetch_add_explicit(&histy[2 * i], vy & 0xffffu, memory_order_relaxed);
            if (vy >> 16) atomic_fetch_add_explicit(&histy[2 * i + 1], vy >> 16, memory_order_relaxed);
        }
    }
    if (lid == 0) {  // per-group partial sums; the CPU adds them in f64
        float2 sum = float2(0.0f);
        uint c = 0;
        for (uint t = 0; t < TG; t++) {
            sum = ff_add2(sum, tsum[t]);
            c += tcode[t];
        }
        partial[gid] = float4(sum.x, sum.y, as_type<float>(c), 0.0f);
    }
}
"#;

#[repr(C)]
struct RowTap {
    j0: u32,
    j1: u32,
    wv: f32,
}

struct Gpu {
    queue: metal::CommandQueue,
    pipeline: ComputePipelineState,
    consts: Vec<Buffer>, // P, F, rows, nits, ylut, yedges
    n_tg: u64,
    with_y: bool,
}

struct Slot {
    hist: Buffer,
    histy: Buffer,
    maxes: Buffer,
    partial: Buffer,
}

struct InFlight {
    slot: usize,
    cmd: CommandBuffer,
    textures: [*mut c_void; 2],
    owner: Owner,
    meta: [i32; 3],
}

enum Owner {
    Frame(*mut c_void),
    PixelBuffer(*mut c_void),
}

fn shared<T>(device: &Device, data: &[T]) -> Buffer {
    device.new_buffer_with_data(data.as_ptr() as *const c_void, std::mem::size_of_val(data) as u64, MTLResourceOptions::StorageModeShared)
}

impl Gpu {
    fn new(device: &Device, w: usize, h: usize, h_pos: i32, v_pos: i32, with_y: bool) -> Result<Gpu, String> {
        let opts = metal::CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = device.new_library_with_source(SHADER, &opts)?;
        let func = lib.get_function("stats", None)?;
        let pipeline = device.new_compute_pipeline_state_with_function(&func)?;
        let segs = (w as u32).div_ceil(PXT);
        let total = segs * h as u32;
        let (key_shift, ylut, yedges) = common::y_tables();
        let hw = common::horizontal_weights(w, h_pos)?;
        let p = [w as u32, h as u32, segs, PXT, with_y as u32, key_shift, total, 0];
        let f: [f32; 16] = [
            common::INV876, common::INV896, common::CR2R, common::CB2B, common::NEG_KR, common::NEG_KB, common::INV_KG,
            hw[0], hw[1], hw[2], hw[3], hw[4], hw[5], common::YW[0], common::YW[1], common::YW[2],
        ];
        let rows: Vec<RowTap> = common::taps(h, h / 2, v_pos)
            .into_iter()
            .map(|(j0, j1, wv)| RowTap { j0: j0 as u32, j1: j1 as u32, wv })
            .collect();
        let consts = vec![
            shared(device, &p),
            shared(device, &f),
            shared(device, &rows),
            shared(device, &common::nits_lut()),
            shared(device, &ylut),
            shared(device, &yedges),
        ];
        Ok(Gpu { queue: device.new_command_queue(), pipeline, consts, n_tg: (total as u64).div_ceil(TG), with_y })
    }

    fn slot(&self, device: &Device) -> Slot {
        let buf = |n: u64| device.new_buffer(n, MTLResourceOptions::StorageModeShared);
        Slot { hist: buf(4096 * 4), histy: buf(4096 * 4), maxes: buf(16), partial: buf(self.n_tg * 16) }
    }

    fn submit(&self, s: &Slot, luma: &metal::TextureRef, chroma: &metal::TextureRef) -> CommandBuffer {
        let cmd = self.queue.new_command_buffer().to_owned();
        self.encode_stats(&cmd, s, luma, chroma);
        cmd.commit();
        cmd
    }

    /// Clears the slot and encodes the statistics pass into `cmd` (not committed).
    fn encode_stats(&self, cmd: &metal::CommandBufferRef, s: &Slot, luma: &metal::TextureRef, chroma: &metal::TextureRef) {
        for b in [&s.hist, &s.histy, &s.maxes] {
            unsafe { std::ptr::write_bytes(b.contents() as *mut u8, 0, b.length() as usize) };
        }
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.pipeline);
        enc.set_texture(0, Some(luma));
        enc.set_texture(1, Some(chroma));
        for (i, b) in self.consts.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        for (i, b) in [&s.hist, &s.histy, &s.maxes, &s.partial].into_iter().enumerate() {
            enc.set_buffer(6 + i as u64, Some(b), 0);
        }
        enc.dispatch_thread_groups(MTLSize::new(self.n_tg, 1, 1), MTLSize::new(TG, 1, 1));
        enc.end_encoding();
    }

    fn record(&self, s: &Slot, meta: &[i32; 3], out: &mut impl Write) -> std::io::Result<()> {
        let u32s = |b: &Buffer, n: usize| unsafe { std::slice::from_raw_parts(b.contents() as *const u32, n) };
        let partial = unsafe { std::slice::from_raw_parts(s.partial.contents() as *const [f32; 4], self.n_tg as usize) };
        let sum_lin: f64 = partial.iter().map(|p| p[0] as f64 + p[1] as f64).sum();
        let sum_code: u64 = partial.iter().map(|p| p[2].to_bits() as u64).sum();
        let bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        out.write_all(&bytes(u32s(&s.hist, 4096)))?;
        out.write_all(&sum_lin.to_le_bytes())?;
        out.write_all(&sum_code.to_le_bytes())?;
        out.write_all(&bytes(u32s(&s.maxes, 4)))?;
        out.write_all(&meta.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        if self.with_y {
            out.write_all(&bytes(u32s(&s.histy, 4096)))?;
        }
        Ok(())
    }
}

/// Frame source: libavcodec + VideoToolbox, or raw yuv420p10le uploaded into IOSurface buffers.
enum Source {
    Decoder(*mut c_void),
    Raw { file: std::fs::File, w: usize, h: usize },
}

impl Source {
    fn next(&mut self) -> Result<Option<(*mut c_void, Owner, [i32; 3])>, String> {
        match self {
            Source::Decoder(d) => {
                let mut st = 0;
                let f = unsafe { dec_next(*d, &mut st) };
                if f.is_null() {
                    return if st == 0 { Ok(None) } else { Err(format!("decode error {st}")) };
                }
                let pb = unsafe { frame_pixbuf(f) };
                if pb.is_null() {
                    unsafe { frame_free(f) };
                    return Err("decoder returned a software frame".into());
                }
                let mut meta = [-1i32; 3];
                unsafe { frame_meta(f, meta.as_mut_ptr()) };
                Ok(Some((pb, Owner::Frame(f), meta)))
            }
            Source::Raw { file, w, h } => {
                let n = *w * *h * 3 / 2;
                let mut buf = vec![0u8; n * 2];
                match file.read_exact(&mut buf) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
                    Err(e) => return Err(e.to_string()),
                }
                let s: Vec<u16> = buf.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                let (y, rest) = s.split_at(*w * *h);
                let (u, v) = rest.split_at(*w * *h / 4);
                let pb = unsafe { pixbuf_from_yuv420p10(y.as_ptr(), u.as_ptr(), v.as_ptr(), *w, *h) };
                if pb.is_null() {
                    return Err("CVPixelBufferCreate failed".into());
                }
                Ok(Some((pb, Owner::PixelBuffer(pb), [-1; 3])))
            }
        }
    }
}

fn release(f: InFlight) {
    for t in f.textures {
        unsafe { cf_release(t) };
    }
    match f.owner {
        Owner::Frame(p) => unsafe { frame_free(p) },
        Owner::PixelBuffer(p) => unsafe { cf_release(p) },
    }
}

fn open_decoder(path: &str) -> Result<*mut c_void, String> {
    open_layer(path, false)
}

fn open_layer(path: &str, enhancement: bool) -> Result<*mut c_void, String> {
    let cpath = CString::new(path).unwrap();
    let mut err = [0 as c_char; 256];
    let d = unsafe { dec_open(cpath.as_ptr(), enhancement as c_int, err.as_mut_ptr(), 256) };
    if d.is_null() {
        return Err(format!("open {path}: {}", unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy()));
    }
    Ok(d)
}

fn run_stats(args: &[String]) -> Result<(), String> {
    let mut chroma = None;
    let (mut with_y, mut input, mut raw) = (false, None, None);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chroma" => {
                chroma = Some((args[i + 1].parse::<i32>().unwrap(), args[i + 2].parse::<i32>().unwrap()));
                i += 2;
            }
            "--y" => with_y = true,
            "--input" => {
                input = Some(args[i + 1].clone());
                i += 1;
            }
            "--raw" => {
                raw = Some((args[i + 1].parse::<usize>().unwrap(), args[i + 2].parse::<usize>().unwrap(), args[i + 3].clone()));
                i += 3;
            }
            a => return Err(format!("unknown argument {a}")),
        }
        i += 1;
    }
    let (h_pos, v_pos) = chroma.ok_or("--chroma H V is required")?;
    let mut source = match (input, raw) {
        (Some(p), None) => Source::Decoder(open_decoder(&p)?),
        (None, Some((w, h, p))) => Source::Raw { file: std::fs::File::open(&p).map_err(|e| e.to_string())?, w, h },
        _ => return Err("give --input FILE or --raw W H FILE".into()),
    };
    let device = Device::system_default().ok_or("no Metal device")?;
    let cache = unsafe { texcache_create(device.as_ptr() as *mut c_void) };
    if cache.is_null() {
        return Err("CVMetalTextureCacheCreate failed".into());
    }
    let mut out = std::io::BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
    let (mut gpu, mut slots, mut free): (Option<Gpu>, Vec<Slot>, Vec<usize>) = (None, vec![], vec![]);
    let mut flight: VecDeque<InFlight> = VecDeque::new();
    let mut size = (0usize, 0usize);
    let (mut n, t0) = (0usize, Instant::now());
    let harvest = |f: InFlight, gpu: &Gpu, slots: &[Slot], out: &mut std::io::BufWriter<_>| -> Result<usize, String> {
        f.cmd.wait_until_completed();
        if f.cmd.status() != metal::MTLCommandBufferStatus::Completed {
            return Err(format!("command buffer failed: {:?}", f.cmd.status()));
        }
        gpu.record(&slots[f.slot], &f.meta, out).map_err(|e| e.to_string())?;
        let slot = f.slot;
        release(f);
        Ok(slot)
    };
    while let Some((pb, owner, meta)) = source.next()? {
        let (mut fcc, mut ios, mut w, mut h) = (0u32, 0, 0usize, 0usize);
        unsafe { pixbuf_info(pb, &mut fcc, &mut ios, &mut w, &mut h) };
        if fcc != X420 || ios == 0 {
            return Err(format!(
                "frame {n}: pixel format {:?}, IOSurface {ios}: zero-copy needs IOSurface-backed 'x420'",
                String::from_utf8_lossy(&fcc.to_be_bytes())
            ));
        }
        if gpu.is_none() {
            let g = Gpu::new(&device, w, h, h_pos, v_pos, with_y)?;
            slots = (0..IN_FLIGHT).map(|_| g.slot(&device)).collect();
            free = (0..IN_FLIGHT).collect();
            size = (w, h);
            gpu = Some(g);
        }
        if (w, h) != size {
            return Err(format!("frame {n}: size changed to {w}x{h}"));
        }
        let g = gpu.as_ref().unwrap();
        if free.is_empty() {
            let f = flight.pop_front().unwrap();
            free.push(harvest(f, g, &slots, &mut out)?);
            unsafe { texcache_flush(cache) };
        }
        let mut tex = [std::ptr::null_mut(); 2];
        let mut cvt = [std::ptr::null_mut(); 2];
        for (plane, fmt) in [(0usize, metal::MTLPixelFormat::R16Uint), (1, metal::MTLPixelFormat::RG16Uint)] {
            cvt[plane] = unsafe { texcache_plane(cache, pb, plane, fmt as u64, &mut tex[plane]) };
            if cvt[plane].is_null() {
                return Err(format!("frame {n}: no Metal texture for plane {plane}"));
            }
        }
        let slot = free.pop().unwrap();
        let (luma, chroma) = unsafe {
            (metal::TextureRef::from_ptr(tex[0] as *mut _), metal::TextureRef::from_ptr(tex[1] as *mut _))
        };
        let cmd = g.submit(&slots[slot], luma, chroma);
        flight.push_back(InFlight { slot, cmd, textures: cvt, owner, meta });
        n += 1;
    }
    if let Some(g) = gpu.as_ref() {
        while let Some(f) = flight.pop_front() {
            harvest(f, g, &slots, &mut out)?;
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    let bad = if let Source::Decoder(d) = source { unsafe { dec_bad_packets(d) } } else { 0 };
    if let Source::Decoder(d) = source {
        unsafe { dec_close(d) };
    }
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("dvgpu: {n} frames, {:.1} fps, {bad} undecodable packets", n as f64 / dt);
    Ok(())
}

fn run_probe(path: &str) -> Result<(), String> {
    let d = open_decoder(path)?;
    let mut src = Source::Decoder(d);
    let (mut n, mut fourccs, t0) = (0usize, std::collections::BTreeSet::new(), Instant::now());
    while let Some((pb, owner, _)) = src.next()? {
        let (mut fcc, mut ios, mut w, mut h) = (0u32, 0, 0usize, 0usize);
        unsafe { pixbuf_info(pb, &mut fcc, &mut ios, &mut w, &mut h) };
        fourccs.insert((String::from_utf8_lossy(&fcc.to_be_bytes()).to_string(), ios != 0, w, h));
        if let Owner::Frame(f) = owner {
            unsafe { frame_free(f) };
        }
        n += 1;
    }
    unsafe { dec_close(d) };
    println!("frames {n}, {:.1} fps decode only, (format, IOSurface, w, h): {fourccs:?}", n as f64 / t0.elapsed().as_secs_f64());
    Ok(())
}

fn run_insert(source: &str, insertions: &str, destination: &str) -> Result<(), String> {
    let paths = [source, insertions, destination].map(|p| CString::new(p).unwrap());
    let mut err = [0 as c_char; 256];
    let mut packets = 0i64;
    let status = unsafe {
        remux_video_with_insertions(paths[0].as_ptr(), paths[1].as_ptr(), paths[2].as_ptr(), &mut packets, err.as_mut_ptr(), 256)
    };
    if status != 0 {
        return Err(format!("insert: {}", unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy()));
    }
    println!("{packets} packets");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let res = match args.get(1).map(String::as_str) {
        Some("stats") => run_stats(&args[2..]),
        Some("probe") if args.len() == 3 => run_probe(&args[2]),
        Some("compose") => compose::run_compose(&args[2..]),
        Some("insert") if args.len() == 5 => run_insert(&args[2], &args[3], &args[4]),
        _ => Err("usage: dvgpu stats --chroma H V [--y] (--input FILE | --raw W H FILE) | dvgpu probe FILE | \
                  dvgpu compose --chroma H V --input FILE [--y] [--dump K,K.. DIR] | dvgpu insert SOURCE INSERTIONS OUT.mkv".into()),
    };
    if let Err(e) = res {
        eprintln!("dvgpu: {e}");
        std::process::exit(1);
    }
}
