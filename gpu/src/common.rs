//! Definitions of the per-pixel math. Every multiply-add is an explicit fused multiply-add (fma()
//! in the shader), so the results do not depend on whether a compiler contracts a * b + c.

pub const PQ12: usize = 4095;
pub const KR: f32 = 0.2627;
pub const KB: f32 = 0.0593;
pub const KG: f32 = 1.0 - KR - KB;
pub const INV876: f32 = 1.0 / 876.0; // limited-range luma scale, 10 bit
pub const INV896: f32 = 1.0 / 896.0; // limited-range chroma scale, 10 bit
pub const CR2R: f32 = 2.0 * (1.0 - KR); // R' = Y' + CR2R * Cr
pub const CB2B: f32 = 2.0 * (1.0 - KB); // B' = Y' + CB2B * Cb
pub const NEG_KR: f32 = -KR;
pub const NEG_KB: f32 = -KB;
pub const INV_KG: f32 = 1.0 / KG; // G' = (Y' - KR R' - KB B') / KG
pub const YW: [f32; 3] = [0.2627, 0.6780, 0.0593]; // BT.2020 luminance from linear R, G, B

pub fn pq_eotf(e: f64) -> f64 {
    let (m1, m2) = (2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0);
    let (c1, c2, c3) = (3424.0 / 4096.0, 2413.0 / 4096.0 * 32.0, 2392.0 / 4096.0 * 32.0);
    let p = e.clamp(0.0, 1.0).powf(1.0 / m2);
    10000.0 * ((p - c1).max(0.0) / (c2 - c3 * p)).powf(1.0 / m1)
}

/// 16-bit code (code / 65535) -> linear nits, as f32.
pub fn nits_lut() -> Vec<f32> {
    (0..65536).map(|c| pq_eotf(c as f64 / 65535.0) as f32).collect()
}

/// Chroma tap for each luma coordinate: c = (1 - w) * C[i0] + w * C[i1], edges replicated.
/// Chroma sample i sits at luma coordinate 2 i + pos / 256 (FFmpeg's chr_pos convention).
pub fn taps(n_luma: usize, n_chroma: usize, pos: i32) -> Vec<(usize, usize, f32)> {
    (0..n_luma)
        .map(|x| {
            let u = (x as f64 - pos as f64 / 256.0) / 2.0;
            let f = u.floor();
            let clamp = |v: f64| v.max(0.0).min((n_chroma - 1) as f64) as usize;
            (clamp(f), clamp(f + 1.0), (u - f) as f32)
        })
        .collect()
}

/// Horizontal chroma weights for even / odd luma columns over the samples (i-1, i, i+1) of the
/// vertically blended row, edges replicated. Checked against the generic taps on every column.
pub fn horizontal_weights(width: usize, h_pos: i32) -> Result<[f32; 6], String> {
    let cw = width / 2;
    let cols = taps(width, cw, h_pos);
    let tap_w = |x: usize| {
        let (i0, i1, w) = cols[x];
        let mut k = [0f32; 3];
        k[i0 + 1 - x / 2] += 1.0 - w;
        k[i1 + 1 - x / 2] += w;
        k
    };
    let (ev, od) = (tap_w(2), tap_w(3));
    let probe = |j: usize| (j * 7 + 3) as f32;
    let pad = |j: isize| j.clamp(0, cw as isize - 1) as usize;
    for (x, &(i0, i1, w)) in cols.iter().enumerate() {
        let (k, i) = (if x % 2 == 0 { ev } else { od }, (x / 2) as isize);
        let generic = (1.0 - w) * probe(i0) + w * probe(i1);
        let periodic = k[0] * probe(pad(i - 1)) + k[1] * probe(pad(i)) + k[2] * probe(pad(i + 1));
        if (generic - periodic).abs() > 1e-3 {
            return Err(format!("chroma siting {h_pos} is not periodic at column {x}"));
        }
    }
    Ok([ev[0], ev[1], ev[2], od[0], od[1], od[2]])
}

/// Y bin lookup: (key shift, f32 bits >> shift -> number of bin edges <= the cell's smallest
/// value, upper bin edges with +inf appended). Takes the coarsest key with <= 1 edge per cell,
/// so one comparison finishes the lookup.
pub fn y_tables() -> (u32, Vec<u16>, Vec<f32>) {
    let mut edges: Vec<f32> = (0..PQ12).map(|k| pq_eotf((k as f64 + 0.5) / PQ12 as f64) as f32).collect();
    edges.push(f32::INFINITY);
    let count = |v: f32| edges.partition_point(|&e| e <= v);
    let mut shift = 16;
    loop {
        let n_keys = (10000f32.to_bits() >> shift) as usize + 1;
        let lut: Vec<u16> = (0..n_keys).map(|k| count(f32::from_bits((k as u32) << shift)) as u16).collect();
        let ok = (0..n_keys).all(|k| count(f32::from_bits(((k as u32 + 1) << shift) - 1)) - lut[k] as usize <= 1);
        if ok {
            return (shift, lut, edges);
        }
        shift -= 1;
    }
}
