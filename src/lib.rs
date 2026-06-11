//! Shared camera capture, pixel conversion, tag detection and drawing helpers
//! used by the `apriltag-cam` and `topview` binaries.

use anyhow::{bail, Context, Result};
use apriltag::{Detection, Detector, Image as AtImage};
use image::{Rgb, RgbImage};
use v4l::frameinterval::FrameIntervalEnum;
use v4l::video::Capture;
use v4l::{Device, Format, FourCC};

pub const GREEN: u32 = 0x00ff00;
pub const RED: u32 = 0xff0000;
pub const YELLOW: u32 = 0xffff00;

/// Open the device and negotiate a pixel format the converters understand.
pub fn open_camera(
    path: &str,
    width: u32,
    height: u32,
    forced: Option<&str>,
) -> Result<(Device, Format)> {
    let dev = Device::with_path(path).with_context(|| format!("failed to open {path}"))?;
    let mut fmt = dev.format()?;
    fmt.width = width;
    fmt.height = height;
    fmt.fourcc = pick_fourcc(&dev, width, height, forced)?;
    let fmt = dev.set_format(&fmt)?;
    if !matches!(&fmt.fourcc.repr, b"YUYV" | b"MJPG" | b"GREY") {
        // last resort: let the driver pick MJPEG explicitly
        let mut f = fmt;
        f.fourcc = FourCC::new(b"MJPG");
        dev.set_format(&f)?;
    }
    let fmt = dev.format()?;
    println!(
        "capturing {}x{} {} from {path}",
        fmt.width, fmt.height, fmt.fourcc
    );
    Ok((dev, fmt))
}

/// Pick the capture pixel format: uncompressed YUYV when the device advertises
/// it at a usable rate for this size, otherwise MJPG. Cameras commonly list
/// large YUYV modes at 1-2 fps that USB bandwidth cannot actually sustain
/// (delivered as truncated, error-flagged frames).
pub fn pick_fourcc(dev: &Device, w: u32, h: u32, forced: Option<&str>) -> Result<FourCC> {
    if let Some(s) = forced {
        let b: [u8; 4] = s
            .to_ascii_uppercase()
            .into_bytes()
            .try_into()
            .map_err(|_| anyhow::anyhow!("--fourcc must be 4 characters, e.g. MJPG"))?;
        return Ok(FourCC::new(&b));
    }
    let yuyv = max_fps(dev, FourCC::new(b"YUYV"), w, h);
    let mjpg = max_fps(dev, FourCC::new(b"MJPG"), w, h);
    let choice = if yuyv >= 15.0 || mjpg <= 0.0 {
        FourCC::new(b"YUYV")
    } else {
        FourCC::new(b"MJPG")
    };
    println!("format auto-select: YUYV {yuyv:.0} fps / MJPG {mjpg:.0} fps at {w}x{h} -> {choice}");
    Ok(choice)
}

/// Highest frame rate the device advertises for `fourcc` at `w`x`h`; 0.0 if unsupported.
pub fn max_fps(dev: &Device, fourcc: FourCC, w: u32, h: u32) -> f64 {
    let Ok(intervals) = dev.enum_frameintervals(fourcc, w, h) else {
        return 0.0;
    };
    intervals
        .iter()
        .map(|fi| match &fi.interval {
            FrameIntervalEnum::Discrete(f) => f.denominator as f64 / f.numerator as f64,
            FrameIntervalEnum::Stepwise(s) => s.min.denominator as f64 / s.min.numerator as f64,
        })
        .fold(0.0, f64::max)
}

/// Convert one captured buffer into grayscale + 0xRRGGBB pixels.
/// Returns false (counting a skip) for truncated or error-flagged frames.
pub fn convert_frame(
    fmt: &Format,
    buf: &[u8],
    bytesused: u32,
    broken: bool,
    gray: &mut [u8],
    rgb: &mut [u32],
    skipped: &mut u64,
) -> Result<bool> {
    let (w, h) = (fmt.width as usize, fmt.height as usize);
    let used = (bytesused as usize).min(buf.len());
    match &fmt.fourcc.repr {
        b"YUYV" => {
            let stride = if fmt.stride > 0 { fmt.stride as usize } else { w * 2 };
            if broken || used < stride * h {
                *skipped += 1;
                warn_skip(*skipped, used, stride * h);
                return Ok(false);
            }
            yuyv_convert(&buf[..stride * h], stride, w, gray, rgb);
        }
        b"MJPG" => {
            if broken || used == 0 {
                *skipped += 1;
                warn_skip(*skipped, used, 1);
                return Ok(false);
            }
            let img = match image::load_from_memory_with_format(
                &buf[..used],
                image::ImageFormat::Jpeg,
            ) {
                Ok(img) => img.to_rgb8(),
                Err(_) => {
                    *skipped += 1;
                    warn_skip(*skipped, used, 1);
                    return Ok(false); // broken JPEG frame
                }
            };
            if img.dimensions() != (w as u32, h as u32) {
                return Ok(false);
            }
            for (i, p) in img.pixels().enumerate() {
                let [r, g, b] = p.0;
                rgb[i] = u32::from_be_bytes([0, r, g, b]);
                gray[i] = ((77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8) as u8;
            }
        }
        b"GREY" => {
            let stride = if fmt.stride > 0 { fmt.stride as usize } else { w };
            if broken || used < stride * h {
                *skipped += 1;
                warn_skip(*skipped, used, stride * h);
                return Ok(false);
            }
            for row in 0..h {
                gray[row * w..][..w].copy_from_slice(&buf[row * stride..][..w]);
            }
            for (dst, &v) in rgb.iter_mut().zip(gray.iter()) {
                *dst = gray_to_u32(v);
            }
        }
        other => bail!("unsupported pixel format {}", FourCC { repr: *other }),
    }
    Ok(true)
}

fn warn_skip(skipped: u64, used: usize, expected: usize) {
    if skipped == 1 || skipped % 100 == 0 {
        eprintln!(
            "warning: skipped {skipped} incomplete frame(s) (bytesused {used} < expected \
             {expected}); the camera cannot sustain this mode — try --fourcc MJPG or a \
             lower resolution"
        );
    }
}

pub fn detect(detector: &mut Detector, gray: &[u8], w: usize, h: usize) -> Vec<Detection> {
    let mut img = AtImage::zeros_with_stride(w, h, w).expect("image alloc");
    img.as_slice_mut().copy_from_slice(gray);
    detector.detect(&img)
}

/// Draw detection outlines (green), center crosses (red) and tag IDs (yellow).
pub fn overlay(rgb: &mut [u32], w: usize, h: usize, detections: &[Detection]) {
    for det in detections {
        let c = det.corners();
        for i in 0..4 {
            draw_line(rgb, w, h, c[i], c[(i + 1) % 4], GREEN);
        }
        let [cx, cy] = det.center();
        draw_line(rgb, w, h, [cx - 6.0, cy], [cx + 6.0, cy], RED);
        draw_line(rgb, w, h, [cx, cy - 6.0], [cx, cy + 6.0], RED);
        draw_number(rgb, w, h, cx as i64 + 8, cy as i64 - 8, det.id(), 3, YELLOW);
    }
}

pub fn yuyv_convert(buf: &[u8], stride: usize, w: usize, gray: &mut [u8], rgb: &mut [u32]) {
    for (row, line) in buf.chunks_exact(stride).enumerate() {
        let base = row * w;
        for (i, px) in line[..w * 2].chunks_exact(4).enumerate() {
            let (y0, u, y1, v) = (px[0], px[1] as f32 - 128.0, px[2], px[3] as f32 - 128.0);
            gray[base + 2 * i] = y0;
            gray[base + 2 * i + 1] = y1;
            rgb[base + 2 * i] = yuv_to_u32(y0 as f32, u, v);
            rgb[base + 2 * i + 1] = yuv_to_u32(y1 as f32, u, v);
        }
    }
}

pub fn yuv_to_u32(y: f32, u: f32, v: f32) -> u32 {
    let r = (y + 1.402 * v).clamp(0.0, 255.0) as u32;
    let g = (y - 0.344 * u - 0.714 * v).clamp(0.0, 255.0) as u32;
    let b = (y + 1.772 * u).clamp(0.0, 255.0) as u32;
    (r << 16) | (g << 8) | b
}

pub fn gray_to_u32(v: u8) -> u32 {
    let v = v as u32;
    (v << 16) | (v << 8) | v
}

pub fn draw_line(rgb: &mut [u32], w: usize, h: usize, p0: [f64; 2], p1: [f64; 2], color: u32) {
    let (mut x0, mut y0) = (p0[0].round() as i64, p0[1].round() as i64);
    let (x1, y1) = (p1[0].round() as i64, p1[1].round() as i64);
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        // 2px thick so it stays visible on high-res frames
        put_pixel(rgb, w, h, x0, y0, color);
        put_pixel(rgb, w, h, x0 + 1, y0, color);
        put_pixel(rgb, w, h, x0, y0 + 1, color);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

pub fn put_pixel(rgb: &mut [u32], w: usize, h: usize, x: i64, y: i64, color: u32) {
    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
        rgb[y as usize * w + x as usize] = color;
    }
}

/// 3x5 bitmap digits, one row per element, 3 LSBs used.
const DIGITS: [[u8; 5]; 10] = [
    [0b111, 0b101, 0b101, 0b101, 0b111], // 0
    [0b010, 0b110, 0b010, 0b010, 0b111], // 1
    [0b111, 0b001, 0b111, 0b100, 0b111], // 2
    [0b111, 0b001, 0b111, 0b001, 0b111], // 3
    [0b101, 0b101, 0b111, 0b001, 0b001], // 4
    [0b111, 0b100, 0b111, 0b001, 0b111], // 5
    [0b111, 0b100, 0b111, 0b101, 0b111], // 6
    [0b111, 0b001, 0b001, 0b001, 0b001], // 7
    [0b111, 0b101, 0b111, 0b101, 0b111], // 8
    [0b111, 0b101, 0b111, 0b001, 0b111], // 9
];

pub fn draw_number(
    rgb: &mut [u32],
    w: usize,
    h: usize,
    x: i64,
    y: i64,
    n: usize,
    scale: i64,
    color: u32,
) {
    let digits: Vec<usize> = n
        .to_string()
        .bytes()
        .map(|b| (b - b'0') as usize)
        .collect();
    for (k, &d) in digits.iter().enumerate() {
        let ox = x + k as i64 * 4 * scale;
        for (row, bits) in DIGITS[d].iter().enumerate() {
            for col in 0..3 {
                if bits & (0b100 >> col) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            put_pixel(
                                rgb,
                                w,
                                h,
                                ox + col as i64 * scale + sx,
                                y + row as i64 * scale + sy,
                                color,
                            );
                        }
                    }
                }
            }
        }
    }
}

pub fn save_frame(rgb: &[u32], w: usize, h: usize, path: &str) -> Result<()> {
    let mut img = RgbImage::new(w as u32, h as u32);
    for (i, p) in img.pixels_mut().enumerate() {
        let v = rgb[i];
        *p = Rgb([(v >> 16) as u8, (v >> 8) as u8, v as u8]);
    }
    img.save(path).with_context(|| format!("failed to save {path}"))?;
    Ok(())
}
