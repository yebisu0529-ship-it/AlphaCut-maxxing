use std::{
    collections::VecDeque,
    ffi::OsString,
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use image::{
    DynamicImage, ImageDecoder, ImageEncoder, ImageReader, RgbaImage,
    codecs::png::{CompressionType, FilterType, PngEncoder},
};
use serde::{Deserialize, Serialize};

use crate::Device;

pub const SUPPORTED_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"];

/// Lowest supported cutout strength: the softest possible edge blending.
pub const MIN_STRENGTH: i8 = -100;

/// Highest supported cutout strength: the hardest, most aggressive edge cut.
pub const MAX_STRENGTH: i8 = 100;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub input: PathBuf,
    pub output: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Cutout {
    pub input: PathBuf,
    pub output: PathBuf,
    pub width: u32,
    pub height: u32,
    pub device: Device,
    pub elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback: Option<String>,
}

pub fn load_image(path: &Path) -> Result<DynamicImage> {
    load_image_with_icc(path).map(|(image, _)| image)
}

pub(crate) fn load_image_with_icc(path: &Path) -> Result<(DynamicImage, Option<Vec<u8>>)> {
    ensure!(path.is_file(), "Image file is missing: {}", path.display());
    let file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let mut reader = ImageReader::new(BufReader::new(file)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    reader.limits(limits);
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("Unsupported image: {}", path.display()))?;
    let (width, height) = decoder.dimensions();
    ensure!(width > 0 && height > 0, "Image has zero dimensions");
    ensure!(
        u64::from(width) * u64::from(height) <= 50_000_000,
        "Image exceeds 50 megapixels"
    );
    let orientation = decoder.orientation()?;
    let icc = decoder
        .icc_profile()
        .ok()
        .flatten()
        .filter(|profile| !profile.is_empty());
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok((image, icc))
}

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

pub(crate) fn model_pixels(image: &DynamicImage, size: u32) -> Vec<f32> {
    match image {
        DynamicImage::ImageRgb8(rgb) => {
            model_pixels_rgb::<3>(rgb.as_raw(), rgb.width(), rgb.height(), size)
        }
        DynamicImage::ImageRgba8(rgba) => {
            model_pixels_rgb::<4>(rgba.as_raw(), rgba.width(), rgba.height(), size)
        }
        _ => {
            let rgb = image.to_rgb8();
            model_pixels_rgb::<3>(rgb.as_raw(), rgb.width(), rgb.height(), size)
        }
    }
}

fn model_pixels_rgb<const CHANNELS: usize>(
    pixels: &[u8],
    width: u32,
    height: u32,
    size: u32,
) -> Vec<f32> {
    let (width, height) = (width as usize, height as usize);
    let size = size as usize;
    let plane = size * size;
    let mut normalized = vec![0.0; 3 * plane];
    let x_taps = lanczos4(width, size);
    let y_taps = lanczos4(height, size);
    // Destination rows use monotonically increasing source rows and need at most eight at a time.
    let mut cached_rows = vec![vec![[0.0; 3]; size]; 8];
    let mut row_numbers = [None; 8];
    for (y, vertical) in y_taps.iter().enumerate() {
        for &(sy, _) in vertical {
            let slot = sy % 8;
            if row_numbers[slot] == Some(sy) {
                continue;
            }
            let row = &pixels[sy * width * CHANNELS..(sy + 1) * width * CHANNELS];
            for (dest, horizontal) in cached_rows[slot].iter_mut().zip(&x_taps) {
                *dest = [0.0; 3];
                for &(sx, weight) in horizontal {
                    for c in 0..3 {
                        dest[c] += f32::from(row[CHANNELS * sx + c]) * weight;
                    }
                }
            }
            row_numbers[slot] = Some(sy);
        }
        for x in 0..size {
            let mut pixel = [0.0; 3];
            for &(sy, weight) in vertical {
                let rgb = &cached_rows[sy % 8][x];
                for c in 0..3 {
                    pixel[c] += rgb[c] * weight;
                }
            }
            for c in 0..3 {
                let value = pixel[c].round_ties_even().clamp(0.0, 255.0) / 255.0;
                normalized[c * plane + y * size + x] = (value - MEAN[c]) / STD[c];
            }
        }
    }
    normalized
}

pub(crate) fn flip_nchw_horizontal(pixels: &[f32], size: usize) -> Vec<f32> {
    debug_assert_eq!(pixels.len(), 3 * size * size);
    let plane = size * size;
    let mut flipped = vec![0.0; pixels.len()];
    for (source, target) in pixels
        .chunks_exact(plane)
        .zip(flipped.chunks_exact_mut(plane))
    {
        for (row, target_row) in source.chunks_exact(size).zip(target.chunks_exact_mut(size)) {
            for (index, value) in row.iter().rev().enumerate() {
                target_row[index] = *value;
            }
        }
    }
    flipped
}

pub(crate) fn average_flipped_alpha(primary: &[f32], flipped: &[f32], size: usize) -> Vec<f32> {
    debug_assert_eq!(primary.len(), size * size);
    debug_assert_eq!(flipped.len(), size * size);
    primary
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let x = index % size;
            let y = index / size;
            0.5 * (value + flipped[y * size + (size - 1 - x)])
        })
        .collect()
}

fn lanczos4(source: usize, target: usize) -> Vec<[(usize, f32); 8]> {
    (0..target)
        .map(|position| {
            let center = (position as f64 + 0.5) * source as f64 / target as f64 - 0.5;
            let start = center.floor() as isize - 3;
            let mut weights = [0.0; 8];
            for (i, weight) in weights.iter_mut().enumerate() {
                let distance = center - (start + i as isize) as f64;
                *weight = sinc(distance) * sinc(distance / 4.0);
            }
            let total: f64 = weights.iter().sum();
            std::array::from_fn(|i| {
                let pixel = (start + i as isize).clamp(0, source as isize - 1) as usize;
                (pixel, (weights[i] / total) as f32)
            })
        })
        .collect()
}

fn sinc(value: f64) -> f64 {
    if value == 0.0 {
        1.0
    } else {
        let angle = value * std::f64::consts::PI;
        angle.sin() / angle
    }
}

/// Re-maps a raw mask into the composited alpha according to the cutout strength:
/// `0` keeps it unchanged, positive values raise contrast for crisper edges, and
/// negative values lower it for a softer blend.
pub fn adjust_mask(mask: f32, strength: i8) -> f32 {
    let mask = mask.clamp(0.0, 1.0);
    let s = strength.clamp(MIN_STRENGTH, MAX_STRENGTH);
    if s == 0 {
        return mask;
    }
    if s > 0 {
        let t = f32::from(s) / 100.0;
        let low = 0.55 * t;
        let gamma = 1.0 + 1.5 * t;
        ((mask - low) / (1.0 - low)).clamp(0.0, 1.0).powf(gamma)
    } else {
        let t = f32::from(-s) / 100.0;
        let high = 1.0 - 0.55 * t;
        let gamma = 1.0 / (1.0 + 1.5 * t);
        (mask / high).clamp(0.0, 1.0).powf(gamma)
    }
}

pub(crate) fn compose(mut output: RgbaImage, alpha: &[f32], size: u32, strength: i8) -> RgbaImage {
    let (width, height) = output.dimensions();
    let (horizontal, vertical) = (bilinear(width, size), bilinear(height, size));
    let upscale_y = height > size;
    let size = size as usize;
    let sample = |y: usize, &(x0, x1, fx): &(usize, usize, f32)| {
        alpha[y * size + x0] * (1.0 - fx) + alpha[y * size + x1] * fx
    };
    let mut rows = [Vec::new(), Vec::new()];
    let mut cached_rows = [None; 2];
    for (row, &(y0, y1, fy)) in output.rows_mut().zip(&vertical) {
        let apply = |pixel: &mut image::Rgba<u8>, top: f32, bottom: f32| {
            let mask = adjust_mask(top * (1.0 - fy) + bottom * fy, strength);
            let out_alpha = (f32::from(pixel[3]) * mask).round() as u8;
            if out_alpha == 0 {
                pixel.0 = [0, 0, 0, 0];
            } else {
                pixel[3] = out_alpha;
            }
        };
        if upscale_y {
            // Adjacent output rows can share both horizontally interpolated mask rows.
            for y in [y0, y1] {
                let slot = y % 2;
                if cached_rows[slot] != Some(y) {
                    rows[slot].clear();
                    rows[slot].extend(horizontal.iter().map(|x| sample(y, x)));
                    cached_rows[slot] = Some(y);
                }
            }
            for ((pixel, &top), &bottom) in row.zip(&rows[y0 % 2]).zip(&rows[y1 % 2]) {
                apply(pixel, top, bottom);
            }
        } else {
            for (pixel, x) in row.zip(&horizontal) {
                apply(pixel, sample(y0, x), sample(y1, x));
            }
        }
    }
    output
}

/// Bilinearly samples a `size * size` model mask into a row-major `width * height`
/// grid using the same sampling as [`compose`]. Returns an empty vector when the
/// dimensions are zero or `alpha` is too short.
pub fn sample_mask_for_dimensions(alpha: &[f32], size: u32, width: u32, height: u32) -> Vec<f32> {
    let plane = (size as usize).saturating_mul(size as usize);
    if size == 0 || width == 0 || height == 0 || alpha.len() < plane {
        return Vec::new();
    }
    let (horizontal, vertical) = (bilinear(width, size), bilinear(height, size));
    let size = size as usize;
    let mut sampled = vec![0.0; (width as usize).saturating_mul(height as usize)];
    for (y, &(y0, y1, fy)) in vertical.iter().enumerate() {
        let row = &mut sampled[y * width as usize..(y + 1) * width as usize];
        for (value, &(x0, x1, fx)) in row.iter_mut().zip(&horizontal) {
            let top = alpha[y0 * size + x0] * (1.0 - fx) + alpha[y0 * size + x1] * fx;
            let bottom = alpha[y1 * size + x0] * (1.0 - fx) + alpha[y1 * size + x1] * fx;
            *value = (top * (1.0 - fy) + bottom * fy).clamp(0.0, 1.0);
        }
    }
    sampled
}

/// Quantizes mask values in `[0.0, 1.0]` into 16-bit integers for cache storage.
pub fn quantize_mask_u16(alpha: &[f32]) -> Vec<u16> {
    alpha
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
        .collect()
}

/// Alpha at or above which a mask pixel counts as part of an object core.
const CORE_THRESHOLD: u16 = 6554;

/// A click may sit this many pixels away from the nearest core pixel.
const SEED_SEARCH_RADIUS: isize = 12;

/// Sub-threshold edge pixels within this many steps of a core join its object.
const HALO_RADIUS: u8 = 10;

/// How a clicked object rewrites the active cutout mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectPickMode {
    /// Erases every foreground object except the clicked one.
    KeepOnly,
    /// Brings the clicked object back from the base model mask.
    AddFromBase,
    /// Erases only the clicked object.
    Remove,
}

/// Selects the object under a click and rewrites `active_mask` in place.
///
/// The nearest core pixel (`value >= CORE_THRESHOLD`) within
/// `SEED_SEARCH_RADIUS` of the click seeds an 8-connected flood fill over the
/// clicked core component. Every other core component gets its own label, and a
/// short multi-source flood then pulls sub-threshold edge pixels into the
/// neighbouring object so anti-aliased borders stay attached. Returns `true`
/// when any active mask pixel changed, and `false` without touching
/// `active_mask` when the inputs are invalid or no core pixel is near enough.
pub fn pick_object_in_mask(
    base_mask: &[u16],
    active_mask: &mut [u16],
    mask_size: u32,
    norm_x: f32,
    norm_y: f32,
    mode: ObjectPickMode,
) -> bool {
    let stride = mask_size as usize;
    let Some(plane) = stride.checked_mul(stride) else {
        return false;
    };
    if plane == 0
        || base_mask.len() != plane
        || active_mask.len() != plane
        || !norm_x.is_finite()
        || !norm_y.is_finite()
    {
        return false;
    }
    // Reading the active mask through an immutable reborrow ends before the
    // write-back pass below, so no copy of the source pixels is needed.
    let source: &[u16] = if mode == ObjectPickMode::AddFromBase {
        base_mask
    } else {
        &*active_mask
    };

    let span = mask_size as isize;
    let last = (mask_size - 1) as f32;
    let cx = (norm_x.clamp(0.0, 1.0) * last).round() as usize;
    let cy = (norm_y.clamp(0.0, 1.0) * last).round() as usize;
    let mut seed = None;
    if source[cy * stride + cx] >= CORE_THRESHOLD {
        seed = Some((cx, cy));
    } else {
        // Scanning in row order resolves equal distances the same way every time.
        let mut best_distance = u32::MAX;
        for dy in -SEED_SEARCH_RADIUS..=SEED_SEARCH_RADIUS {
            let sy = cy as isize + dy;
            if sy < 0 || sy >= span {
                continue;
            }
            for dx in -SEED_SEARCH_RADIUS..=SEED_SEARCH_RADIUS {
                let sx = cx as isize + dx;
                if sx < 0 || sx >= span {
                    continue;
                }
                if source[sy as usize * stride + sx as usize] < CORE_THRESHOLD {
                    continue;
                }
                let distance = (dx * dx + dy * dy) as u32;
                if distance < best_distance {
                    best_distance = distance;
                    seed = Some((sx as usize, sy as usize));
                }
            }
        }
    }
    let Some((sx, sy)) = seed else {
        return false;
    };

    // Pass 1 marks the clicked core component so soft edges can follow it.
    let mut labels = vec![0u8; plane];
    let mut queue = VecDeque::new();
    labels[sy * stride + sx] = 1;
    queue.push_back(sy * stride + sx);
    while let Some(current) = queue.pop_front() {
        let x = (current % stride) as isize;
        let y = (current / stride) as isize;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || ny < 0 || nx >= span || ny >= span {
                    continue;
                }
                let neighbor = ny as usize * stride + nx as usize;
                if labels[neighbor] == 0 && source[neighbor] >= CORE_THRESHOLD {
                    labels[neighbor] = 1;
                    queue.push_back(neighbor);
                }
            }
        }
    }
    // Remaining core components keep their own label and join the halo frontier.
    for (index, &value) in source.iter().enumerate() {
        if value >= CORE_THRESHOLD {
            if labels[index] == 0 {
                labels[index] = 2;
            }
            queue.push_back(index);
        }
    }
    for _ in 0..HALO_RADIUS {
        let wave = queue.len();
        for _ in 0..wave {
            let Some(current) = queue.pop_front() else {
                break;
            };
            let label = labels[current];
            let x = (current % stride) as isize;
            let y = (current / stride) as isize;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx < 0 || ny < 0 || nx >= span || ny >= span {
                        continue;
                    }
                    let neighbor = ny as usize * stride + nx as usize;
                    if labels[neighbor] == 0 && source[neighbor] > 0 {
                        labels[neighbor] = label;
                        queue.push_back(neighbor);
                    }
                }
            }
        }
    }

    let mut changed = false;
    match mode {
        ObjectPickMode::KeepOnly => {
            for (index, slot) in active_mask.iter_mut().enumerate() {
                if labels[index] != 1 && *slot != 0 {
                    *slot = 0;
                    changed = true;
                }
            }
        }
        ObjectPickMode::Remove => {
            for (index, slot) in active_mask.iter_mut().enumerate() {
                if labels[index] == 1 && *slot != 0 {
                    *slot = 0;
                    changed = true;
                }
            }
        }
        ObjectPickMode::AddFromBase => {
            for (index, slot) in active_mask.iter_mut().enumerate() {
                if labels[index] == 1 && base_mask[index] > *slot {
                    *slot = base_mask[index];
                    changed = true;
                }
            }
        }
    }
    changed
}

/// One erase or restore brush drag in normalized image coordinates.
///
/// The radius is relative to the shorter image side, so a fixed `radius_norm`
/// paints a true circle on non-square images.
#[derive(Clone, Copy, Debug)]
pub struct BrushStroke {
    /// Start of the drag in normalized image coordinates.
    pub from: (f32, f32),
    /// End of the drag in normalized image coordinates.
    pub to: (f32, f32),
    /// Brush radius relative to the shorter image side.
    pub radius_norm: f32,
    /// Displayed width of the image the coordinates refer to.
    pub image_width: u32,
    /// Displayed height of the image the coordinates refer to.
    pub image_height: u32,
    /// Erases toward zero when true and restores from the base mask when false.
    pub erase: bool,
}

/// Applies one erase or restore brush drag to the active mask.
///
/// Erase lowers pixels toward zero and never raises them, restore raises pixels
/// back toward the base mask and never paints over base background. Pixels
/// within 65 percent of the radius are touched at full strength and the rest
/// fall off smoothly toward the rim. Returns `true` when any active mask pixel
/// changed, and `false` when the inputs are invalid.
pub fn apply_brush_stroke(
    base_mask: &[u16],
    active_mask: &mut [u16],
    mask_size: u32,
    stroke: &BrushStroke,
) -> bool {
    let stride = mask_size as usize;
    let Some(plane) = stride.checked_mul(stride) else {
        return false;
    };
    if plane == 0
        || base_mask.len() != plane
        || active_mask.len() != plane
        || !stroke.from.0.is_finite()
        || !stroke.from.1.is_finite()
        || !stroke.to.0.is_finite()
        || !stroke.to.1.is_finite()
        || !stroke.radius_norm.is_finite()
        || stroke.radius_norm <= 0.0
    {
        return false;
    }
    let (fx, fy) = stroke.from;
    let (tx, ty) = stroke.to;
    let width = stroke.image_width.max(1) as f32;
    let height = stroke.image_height.max(1) as f32;
    let min_side = width.min(height);
    // Scaling each axis by its side over the shorter side turns the radius into
    // a true circle distance in the scaled space.
    let scale_x = width / min_side;
    let scale_y = height / min_side;
    let radius = stroke.radius_norm;
    let (ax, ay) = (fx * scale_x, fy * scale_y);
    let (bx, by) = (tx * scale_x, ty * scale_y);
    let span_f = mask_size as f32;
    let lo_x = (ax.min(bx) - radius) / scale_x;
    let hi_x = (ax.max(bx) + radius) / scale_x;
    let lo_y = (ay.min(by) - radius) / scale_y;
    let hi_y = (ay.max(by) + radius) / scale_y;
    let min_x = ((lo_x * span_f - 0.5).ceil() as usize).min(stride - 1);
    let max_x = ((hi_x * span_f - 0.5).floor() as usize).min(stride - 1);
    let min_y = ((lo_y * span_f - 0.5).ceil() as usize).min(stride - 1);
    let max_y = ((hi_y * span_f - 0.5).floor() as usize).min(stride - 1);

    let mut changed = false;
    for my in min_y..=max_y {
        for mx in min_x..=max_x {
            let px = (mx as f32 + 0.5) / span_f * scale_x;
            let py = (my as f32 + 0.5) / span_f * scale_y;
            let distance = distance_to_segment(px, py, ax, ay, bx, by);
            if distance >= radius {
                continue;
            }
            // Full strength in the inner band and a smooth Hermite falloff outside.
            let t = (distance / radius).clamp(0.0, 1.0);
            let weight = if t <= 0.65 {
                1.0
            } else {
                let s = 1.0 - (t - 0.65) / 0.35;
                s * s * (3.0 - 2.0 * s)
            };
            let index = my * stride + mx;
            let next = if stroke.erase {
                let limit = ((1.0 - weight) * 65535.0).round() as u16;
                active_mask[index].min(limit)
            } else {
                let restored = (f32::from(base_mask[index]) * weight).round() as u16;
                active_mask[index].max(restored)
            };
            if next != active_mask[index] {
                active_mask[index] = next;
                changed = true;
            }
        }
    }
    changed
}

/// Euclidean distance from a point to the closed segment between two endpoints.
fn distance_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let length_sq = vx * vx + vy * vy;
    let projection = if length_sq > 0.0 {
        ((wx * vx + wy * vy) / length_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let nearest_x = ax + projection * vx;
    let nearest_y = ay + projection * vy;
    ((px - nearest_x) * (px - nearest_x) + (py - nearest_y) * (py - nearest_y)).sqrt()
}

/// Bilinearly samples a cached 16-bit `size * size` model mask into a row-major
/// `width * height` grid using the same sampling as
/// [`sample_mask_for_dimensions`], reading the 16-bit values directly instead of
/// first copying the whole mask into floats. Returns an empty vector when the
/// dimensions are zero or `mask_u16` is too short.
pub fn sample_mask_u16_for_dimensions(
    mask_u16: &[u16],
    size: u32,
    width: u32,
    height: u32,
) -> Vec<f32> {
    let plane = (size as usize).saturating_mul(size as usize);
    if size == 0 || width == 0 || height == 0 || mask_u16.len() < plane {
        return Vec::new();
    }
    let (horizontal, vertical) = (bilinear(width, size), bilinear(height, size));
    let size = size as usize;
    let mut sampled = vec![0.0; (width as usize).saturating_mul(height as usize)];
    for (y, &(y0, y1, fy)) in vertical.iter().enumerate() {
        let row = &mut sampled[y * width as usize..(y + 1) * width as usize];
        for (value, &(x0, x1, fx)) in row.iter_mut().zip(&horizontal) {
            let top = f32::from(mask_u16[y0 * size + x0]) / 65535.0 * (1.0 - fx)
                + f32::from(mask_u16[y0 * size + x1]) / 65535.0 * fx;
            let bottom = f32::from(mask_u16[y1 * size + x0]) / 65535.0 * (1.0 - fx)
                + f32::from(mask_u16[y1 * size + x1]) / 65535.0 * fx;
            *value = (top * (1.0 - fy) + bottom * fy).clamp(0.0, 1.0);
        }
    }
    sampled
}

fn bilinear(target: u32, source: u32) -> Vec<(usize, usize, f32)> {
    let scale = source as f32 / target as f32;
    (0..target)
        .map(|pixel| {
            let coord = ((pixel as f32 + 0.5) * scale - 0.5).clamp(0.0, (source - 1) as f32);
            let low = coord.floor() as usize;
            (low, (low + 1).min(source as usize - 1), coord - low as f32)
        })
        .collect()
}

pub(crate) fn save_png(
    input: &Path,
    output: Option<&Path>,
    image: &RgbaImage,
    icc_profile: Option<&[u8]>,
) -> Result<PathBuf> {
    let output = output.map(std::path::absolute).transpose()?;
    if let Some(path) = &output {
        ensure!(
            path.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png")),
            "The output path must end in .png"
        );
        ensure!(
            path.symlink_metadata().is_err(),
            "Output already exists: {}",
            path.display()
        );
    }
    let parent = output
        .as_deref()
        .unwrap_or(input)
        .parent()
        .context("No output folder")?;
    ensure!(
        parent.is_dir(),
        "Output folder is missing: {}",
        parent.display()
    );
    let mut temp = tempfile::Builder::new()
        .prefix(".ben3-")
        .suffix(".tmp")
        .tempfile_in(parent)?;
    {
        let mut writer = BufWriter::new(temp.as_file_mut());
        let mut encoder =
            PngEncoder::new_with_quality(&mut writer, CompressionType::Fast, FilterType::Adaptive);
        if let Some(icc) = icc_profile.filter(|profile| !profile.is_empty()) {
            let _ = encoder.set_icc_profile(icc.to_vec());
        }
        encoder.write_image(
            image.as_raw(),
            image.width(),
            image.height(),
            image::ExtendedColorType::Rgba8,
        )?;
        writer.flush()?;
    }
    temp.as_file().sync_all()?;

    if let Some(path) = output {
        temp.persist_noclobber(&path)
            .with_context(|| format!("Cannot create {}", path.display()))?;
        return Ok(path);
    }
    let stem = input.file_stem().context("No input file name")?;
    for count in 1.. {
        let mut name = OsString::from(stem);
        name.push("_cutout");
        if count > 1 {
            name.push(format!(" ({count})"));
        }
        name.push(".png");
        let path = parent.join(name);
        match temp.persist_noclobber(&path) {
            Ok(_) => return Ok(path),
            Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => {
                temp = error.file
            }
            Err(error) => {
                return Err(error).with_context(|| format!("Cannot create {}", path.display()));
            }
        }
    }
    unreachable!()
}

/// Recomposites the input image with a cached 16-bit `mask_size * mask_size` model
/// mask, applies `strength`, and saves the result like a fresh cutout run.
pub fn recompose_and_save_png(
    input: &Path,
    output: Option<&Path>,
    mask_u16: &[u16],
    mask_size: u32,
    strength: i8,
) -> Result<PathBuf> {
    ensure!(
        (MIN_STRENGTH..=MAX_STRENGTH).contains(&strength),
        "Cutout strength must be between {MIN_STRENGTH} and {MAX_STRENGTH}"
    );
    ensure!(
        mask_size > 0 && mask_u16.len() == (mask_size as usize).saturating_mul(mask_size as usize),
        "Invalid cached model mask dimensions"
    );
    let input = std::path::absolute(input)?;
    let (image, icc_profile) = load_image_with_icc(&input)?;
    let alpha: Vec<f32> = mask_u16.iter().map(|&v| f32::from(v) / 65535.0).collect();
    let rgba = compose(image.into_rgba8(), &alpha, mask_size, strength);
    save_png(&input, output, &rgba, icc_profile.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_pixels_normalizes_rgb_into_channel_planes() {
        let rgb = image::RgbImage::from_fn(256, 1, |x, _| {
            let value = x as u8;
            image::Rgb([value, value.wrapping_mul(17), 255 - value])
        });
        let input = DynamicImage::ImageRgb8(rgb.clone());
        let pixels = model_pixels(&input, 256);
        assert_eq!(pixels.len(), 3 * 256 * 256);
        for c in 0..3 {
            for y in 0..256 {
                for x in 0..256 {
                    let value = f32::from(rgb.get_pixel(x as u32, 0)[c]);
                    let expected = (value / 255.0 - MEAN[c]) / STD[c];
                    assert_eq!(
                        pixels[c * 256 * 256 + y * 256 + x].to_bits(),
                        expected.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn model_pixels_matches_rgb_conversion() {
        for (width, height) in [(1, 1), (1, 13), (17, 1), (7, 11), (23, 19)] {
            let source =
                DynamicImage::ImageRgba16(image::ImageBuffer::from_fn(width, height, |x, y| {
                    image::Rgba([
                        (x * 4099 + y * 8191) as u16,
                        (x * 32749 + y * 127) as u16,
                        (x * 16381 + y * 1021) as u16,
                        [0, 257, 32768, 65535][((x + y) % 4) as usize],
                    ])
                }));
            let mut rgba = source.to_rgba8();
            rgba.set_color_space(image::metadata::Cicp::DISPLAY_P3)
                .unwrap();
            let floats =
                DynamicImage::ImageRgba32F(image::ImageBuffer::from_fn(width, height, |x, y| {
                    image::Rgba([x as f32 / 7.0 - 0.5, y as f32 / 3.0, 0.12345, 0.0])
                }));
            for input in [
                DynamicImage::ImageRgb8(source.to_rgb8()),
                DynamicImage::ImageRgba8(rgba),
                DynamicImage::ImageLuma8(source.to_luma8()),
                DynamicImage::ImageLumaA8(source.to_luma_alpha8()),
                DynamicImage::ImageRgb16(source.to_rgb16()),
                source.clone(),
                DynamicImage::ImageLuma16(source.to_luma16()),
                DynamicImage::ImageLumaA16(source.to_luma_alpha16()),
                DynamicImage::ImageRgb32F(floats.to_rgb32f()),
                floats,
            ] {
                let rgb = DynamicImage::ImageRgb8(input.to_rgb8());
                for size in [1, 9, 32] {
                    let actual = model_pixels(&input, size);
                    let expected = model_pixels(&rgb, size);
                    assert_eq!(actual.len(), expected.len());
                    for (actual, expected) in actual.iter().zip(expected) {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn soft_alpha_preserves_transparency_and_rgb() {
        let image = RgbaImage::from_pixel(2, 1, image::Rgba([15, 75, 152, 128]));
        let output = compose(image, &[0.25, 0.75, 0.25, 0.75], 2, 0);
        assert_eq!(output.as_raw(), &[15, 75, 152, 32, 15, 75, 152, 96]);
    }

    #[test]
    fn compose_interpolates_across_mask_rows() {
        let mask = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        let image = RgbaImage::from_pixel(2, 6, image::Rgba([15, 75, 152, 128]));
        let output = compose(image, &mask, 3, 0);
        let alpha: Vec<_> = output.pixels().map(|p| p[3]).collect();
        assert_eq!(alpha, [0, 96, 8, 80, 24, 48, 48, 24, 80, 8, 96, 0]);
    }

    #[test]
    fn zero_alpha_clears_background_rgb() {
        let image = RgbaImage::from_pixel(1, 1, image::Rgba([210, 140, 80, 255]));
        let output = compose(image, &[0.0], 1, 0);
        assert_eq!(output.as_raw(), &[0, 0, 0, 0]);
    }

    #[test]
    fn adjust_mask_preserves_identity_endpoints_and_monotonicity() {
        for value in [0.0, 0.2, 0.5, 0.8, 1.0] {
            assert_eq!(adjust_mask(value, 0), value);
        }
        for strength in [-100, -50, 50, 100] {
            assert_eq!(adjust_mask(0.0, strength), 0.0);
            assert_eq!(adjust_mask(1.0, strength), 1.0);
        }
        assert!(adjust_mask(0.5, -50) > 0.5);
        assert!(adjust_mask(0.5, 50) < 0.5);
    }

    #[test]
    fn strength_controls_cutout_aggressiveness() {
        let image = RgbaImage::from_pixel(1, 1, image::Rgba([20, 40, 60, 255]));
        let soft = compose(image.clone(), &[0.5], 1, -50);
        let default = compose(image.clone(), &[0.5], 1, 0);
        let strong = compose(image.clone(), &[0.5], 1, 50);
        assert!(soft.as_raw()[3] > default.as_raw()[3]);
        assert!(default.as_raw()[3] > strong.as_raw()[3]);
    }

    #[test]
    fn flip_nchw_horizontal_round_trips() {
        let size = 4;
        let pixels: Vec<f32> = (0..3 * size * size)
            .map(|i| i as f32 * 0.25 - 3.5)
            .collect();
        let flipped = flip_nchw_horizontal(&pixels, size);
        assert_eq!(flip_nchw_horizontal(&flipped, size), pixels);
    }

    #[test]
    fn flip_nchw_horizontal_mirrors_columns_in_every_channel() {
        let size = 3;
        let value =
            |channel: usize, y: usize, x: usize| f32::from((100 * channel + 10 * y + x) as u8);
        let pixels: Vec<f32> = (0..3 * size * size)
            .map(|i| value(i / (size * size), i / size % size, i % size))
            .collect();
        let flipped = flip_nchw_horizontal(&pixels, size);
        for channel in 0..3 {
            for y in 0..size {
                for x in 0..size {
                    assert_eq!(
                        flipped[channel * size * size + y * size + x],
                        value(channel, y, size - 1 - x)
                    );
                }
            }
        }
    }

    #[test]
    fn average_flipped_alpha_reverses_and_averages() {
        let size = 3;
        let primary: Vec<f32> = (0..size * size).map(|i| i as f32).collect();
        let flipped: Vec<f32> = (0..size * size).map(|i| 100.0 + i as f32).collect();
        let combined = average_flipped_alpha(&primary, &flipped, size);
        for y in 0..size {
            for x in 0..size {
                assert_eq!(
                    combined[y * size + x],
                    0.5 * (primary[y * size + x] + flipped[y * size + (size - 1 - x)])
                );
            }
        }
    }

    #[test]
    fn job_manifests_deserialize_without_new_fields() {
        let job: Job =
            serde_json::from_str(r#"{"input": "a.png", "output": "b.png"}"#).expect("valid job");
        assert_eq!(job.input, PathBuf::from("a.png"));
        assert_eq!(job.output, Some(PathBuf::from("b.png")));
        let job: Job = serde_json::from_str(r#"{"input": "a.png"}"#).expect("valid job");
        assert_eq!(job.input, PathBuf::from("a.png"));
        assert_eq!(job.output, None);
    }

    #[test]
    fn png_outputs_never_replace_existing_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("photo.png");
        let image = RgbaImage::new(1, 1);
        let first = save_png(&input, None, &image, None)?;
        let second = save_png(&input, None, &image, None)?;
        assert_ne!(first, second);
        assert_eq!(second.file_name().unwrap(), "photo_cutout (2).png");
        assert!(save_png(&input, Some(&first), &image, None).is_err());
        assert!(first.is_file());
        Ok(())
    }

    #[test]
    fn png_outputs_preserve_icc_profile() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tagged.png");
        let image = RgbaImage::new(1, 1);
        save_png(&path, Some(&path), &image, Some(&[1, 2, 3, 4]))?;
        let (_, icc) = load_image_with_icc(&path)?;
        assert_eq!(icc, Some(vec![1, 2, 3, 4]));
        Ok(())
    }

    /// Paints one square island core with two soft edge rings into the mask.
    fn paint_island(mask: &mut [u16], size: u32, x0: i32, y0: i32, x1: i32, y1: i32) {
        let span = size as i32;
        for y in (y0 - 2)..=(y1 + 2) {
            for x in (x0 - 2)..=(x1 + 2) {
                if x < 0 || y < 0 || x >= span || y >= span {
                    continue;
                }
                let ring = (x0 - x).max(x - x1).max(y0 - y).max(y - y1).max(0);
                let value = match ring {
                    0 => 65535u16,
                    1 => 5000,
                    _ => 1600,
                };
                mask[y as usize * size as usize + x as usize] = value;
            }
        }
    }

    #[test]
    fn pick_keep_only_and_add_back_islands() {
        let size = 48;
        let mut base = vec![0u16; (size * size) as usize];
        paint_island(&mut base, size, 4, 4, 11, 11);
        paint_island(&mut base, size, 34, 34, 41, 41);
        let norm = |pixel: i32| pixel as f32 / (size - 1) as f32;

        let mut active = base.clone();
        assert!(pick_object_in_mask(
            &base,
            &mut active,
            size,
            norm(8),
            norm(8),
            ObjectPickMode::KeepOnly,
        ));
        for y in 0..size as i32 {
            for x in 0..size as i32 {
                let index = y as usize * size as usize + x as usize;
                let in_island_a = (2..=13).contains(&x) && (2..=13).contains(&y);
                let expected = if in_island_a { base[index] } else { 0 };
                assert_eq!(active[index], expected, "pixel ({x}, {y})");
            }
        }

        assert!(pick_object_in_mask(
            &base,
            &mut active,
            size,
            norm(37),
            norm(37),
            ObjectPickMode::AddFromBase,
        ));
        assert_eq!(active, base);
    }

    #[test]
    fn pick_remove_drops_clicked_island_only() {
        let size = 48;
        let mut base = vec![0u16; (size * size) as usize];
        paint_island(&mut base, size, 4, 4, 11, 11);
        paint_island(&mut base, size, 34, 34, 41, 41);
        let norm = |pixel: i32| pixel as f32 / (size - 1) as f32;
        let mut active = base.clone();

        assert!(pick_object_in_mask(
            &base,
            &mut active,
            size,
            norm(37),
            norm(37),
            ObjectPickMode::Remove,
        ));
        for y in 0..size as i32 {
            for x in 0..size as i32 {
                let index = y as usize * size as usize + x as usize;
                let in_island_b = (32..=43).contains(&x) && (32..=43).contains(&y);
                let expected = if in_island_b { 0 } else { base[index] };
                assert_eq!(active[index], expected, "pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn pick_on_empty_background_is_noop() {
        let size = 48;
        let base = vec![0u16; (size * size) as usize];
        let norm = |pixel: i32| pixel as f32 / (size - 1) as f32;

        let mut active = base.clone();
        assert!(!pick_object_in_mask(
            &base,
            &mut active,
            size,
            norm(10),
            norm(24),
            ObjectPickMode::KeepOnly,
        ));
        assert_eq!(active, base);

        let mut with_island = base.clone();
        paint_island(&mut with_island, size, 4, 4, 11, 11);
        let mut active = with_island.clone();
        assert!(!pick_object_in_mask(
            &with_island,
            &mut active,
            size,
            norm(30),
            norm(30),
            ObjectPickMode::Remove,
        ));
        assert_eq!(active, with_island);

        assert!(!pick_object_in_mask(
            &base,
            &mut active,
            0,
            0.5,
            0.5,
            ObjectPickMode::KeepOnly,
        ));
        assert!(!pick_object_in_mask(
            &base[..base.len() - 1],
            &mut active,
            size,
            0.5,
            0.5,
            ObjectPickMode::KeepOnly,
        ));
        assert!(!pick_object_in_mask(
            &base,
            &mut active,
            size,
            f32::NAN,
            0.5,
            ObjectPickMode::KeepOnly,
        ));
        assert_eq!(active, with_island);
    }

    #[test]
    fn brush_erase_and_restore_respect_base_mask() {
        let size = 32;
        let stride = size as usize;
        let mut base = vec![0u16; stride * stride];
        for y in 10..=20usize {
            for x in 0..stride {
                base[y * stride + x] = 65535;
            }
        }
        let mut active = base.clone();

        let erase_stroke = BrushStroke {
            from: (0.5, 0.0),
            to: (0.5, 1.0),
            radius_norm: 0.1,
            image_width: 32,
            image_height: 32,
            erase: true,
        };
        assert!(apply_brush_stroke(&base, &mut active, size, &erase_stroke));
        for y in 10..=20usize {
            for x in 0..stride {
                let index = y * stride + x;
                match x {
                    14..=17 => assert_eq!(active[index], 0, "cleared gap at ({x}, {y})"),
                    13 | 18 => assert!(
                        (1..base[index]).contains(&active[index]),
                        "soft edge at ({x}, {y})"
                    ),
                    _ => assert_eq!(active[index], base[index], "untouched at ({x}, {y})"),
                }
            }
        }
        for (after, before) in active.iter().zip(base.iter()) {
            assert!(after <= before, "erase must never raise a pixel");
        }
        for y in 10..=20usize {
            assert_eq!(active[13 + y * stride], active[18 + y * stride]);
        }

        let restore_dab = BrushStroke {
            from: (0.5, 0.5),
            to: (0.5, 0.5),
            radius_norm: 0.05,
            image_width: 32,
            image_height: 32,
            erase: false,
        };
        assert!(apply_brush_stroke(&base, &mut active, size, &restore_dab));
        for y in 15..=16usize {
            for x in 15..=16usize {
                assert_eq!(active[y * stride + x], 65535, "restored at ({x}, {y})");
            }
        }
        let soft = active[14 + 15 * stride];
        assert!((1..65535).contains(&soft), "partial restore ring");

        let background_dab = BrushStroke {
            from: (0.5, 0.1),
            to: (0.5, 0.1),
            radius_norm: 0.05,
            image_width: 32,
            image_height: 32,
            erase: false,
        };
        let snapshot = active.clone();
        assert!(!apply_brush_stroke(
            &base,
            &mut active,
            size,
            &background_dab
        ));
        assert_eq!(active, snapshot);
    }

    #[test]
    fn sample_mask_u16_matches_f32_sampler() {
        let size = 16;
        let mut mask: Vec<u16> = (0..size * size)
            .map(|i| ((i * 4099) % 65536) as u16)
            .collect();
        mask[0] = 0;
        mask[1] = 65535;
        let alpha: Vec<f32> = mask.iter().map(|&v| f32::from(v) / 65535.0).collect();
        for (width, height) in [(16, 16), (23, 11), (7, 29), (40, 40)] {
            assert_eq!(
                sample_mask_u16_for_dimensions(&mask, size, width, height),
                sample_mask_for_dimensions(&alpha, size, width, height),
                "{width}x{height}"
            );
        }
        assert!(sample_mask_u16_for_dimensions(&mask, 0, 8, 8).is_empty());
        assert!(sample_mask_u16_for_dimensions(&mask, size, 0, 8).is_empty());
        assert!(sample_mask_u16_for_dimensions(&mask, size, 8, 0).is_empty());
        assert!(sample_mask_u16_for_dimensions(&mask[..mask.len() - 1], size, 8, 8).is_empty());
    }
}
