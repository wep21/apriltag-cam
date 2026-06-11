//! Rectify the Pokemon TCG playmat to a metric top view using the four
//! corner AprilTags (tag36h11 IDs 0-3).
//!
//! Output pixels are normalized to millimeters (1 px = 1 mm by default,
//! see --px-per-mm). The homography is solved from the 4 tag centers once
//! they have been detected at stable positions for --stable-frames
//! consecutive frames; it is then kept (tags may be occluded during play)
//! until the tags are seen again at different positions, which triggers
//! recalibration.
//!
//! Table frame: origin at the table's top-left corner (opponent's right),
//! x to the right, y toward the player, in mm. Tag centers:
//!   ID 3 (25, 25)   ID 2 (W-25, 25)   ID 1 (W-25, H-25)   ID 0 (25, H-25)

use anyhow::{Context, Result};
use apriltag::{Detection, Detector, Family};
use apriltag_cam::{
    convert_frame, detect, draw_number, open_camera, overlay, put_pixel, save_frame, GREEN, RED,
    YELLOW,
};
use clap::Parser;
use minifb::{Key, ScaleMode, Window, WindowOptions};
use std::time::Instant;
use v4l::buffer::{Flags, Type};
use v4l::io::mmap::Stream;
use v4l::io::traits::CaptureStream;

/// Assembled table size: 2x2 letter sheets (612.48 x 792.24 pt each).
const TABLE_W_MM: f64 = 2.0 * 612.48 / 72.0 * 25.4; // 432.17
const TABLE_H_MM: f64 = 2.0 * 792.24 / 72.0 * 25.4; // 559.01
/// Tag centers sit 25 mm from both table edges (black square 30 mm,
/// outer corner 10 mm from the sheet corner).
const TAG_OFF_MM: f64 = 25.0;
const MIN_MARGIN: f32 = 20.0;

/// World position (mm) of each tag center, indexed by tag ID.
fn tag_world(id: usize) -> Option<[f64; 2]> {
    match id {
        3 => Some([TAG_OFF_MM, TAG_OFF_MM]),
        2 => Some([TABLE_W_MM - TAG_OFF_MM, TAG_OFF_MM]),
        1 => Some([TABLE_W_MM - TAG_OFF_MM, TABLE_H_MM - TAG_OFF_MM]),
        0 => Some([TAG_OFF_MM, TABLE_H_MM - TAG_OFF_MM]),
        _ => None,
    }
}

#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// V4L2 device path
    #[arg(long, default_value = "/dev/video0")]
    device: String,

    /// Capture width
    #[arg(long, default_value_t = 1920)]
    width: u32,

    /// Capture height
    #[arg(long, default_value_t = 1080)]
    height: u32,

    /// Force the pixel format (e.g. YUYV, MJPG); default: auto-select
    #[arg(long)]
    fourcc: Option<String>,

    /// Output scale: pixels per millimeter (1.0 -> 432x559 px)
    #[arg(long, default_value_t = 1.0)]
    px_per_mm: f64,

    /// Consecutive stable frames required to lock the homography
    #[arg(long, default_value_t = 5)]
    stable_frames: u32,

    /// Max tag-center movement (camera px) between frames to count as stable
    #[arg(long, default_value_t = 3.5)]
    stable_eps: f64,

    /// Tag-center deviation (camera px) from the locked positions that
    /// triggers recalibration
    #[arg(long, default_value_t = 8.0)]
    move_thresh: f64,

    /// Stop after N frames (0 = run until the window is closed / Ctrl-C)
    #[arg(long, default_value_t = 0)]
    frames: u64,

    /// While locked, run tag detection only every Nth frame; the top view
    /// itself still renders every frame at camera rate
    #[arg(long, default_value_t = 3)]
    detect_every: u64,

    /// Quad decimation (higher = faster, less accurate)
    #[arg(long, default_value_t = 2.0)]
    decimate: f32,

    /// Rectify a single image file instead of the camera (requires --save)
    #[arg(long)]
    image: Option<String>,

    /// Save the final top view PNG on exit
    #[arg(long)]
    save: Option<String>,

    /// Calibrate once: after the first lock, keep rendering with that fixed
    /// homography forever (tag detection and recalibration are disabled)
    #[arg(long)]
    once: bool,

    /// Disable the realtime window
    #[arg(long)]
    no_gui: bool,
}

enum State {
    Calibrating { prev: Option<[[f64; 2]; 4]>, count: u32 },
    Locked { h: [f64; 9], anchor: [[f64; 2]; 4] },
}

fn main() -> Result<()> {
    let args = Args::parse();

    let mut detector = Detector::builder()
        .add_family_bits(Family::tag_36h11(), 2)
        .build()?;
    detector.set_decimation(args.decimate);

    if let Some(path) = &args.image {
        return run_image(&args, &mut detector, path);
    }
    run_camera(&args, &mut detector)
}

/// Tag centers indexed by ID 0-3 if all four are detected (best margin wins
/// on duplicates).
fn centers_of(detections: &[Detection]) -> Option<[[f64; 2]; 4]> {
    let mut best: [Option<(f32, [f64; 2])>; 4] = [None; 4];
    for det in detections {
        let id = det.id();
        if id < 4 && det.decision_margin() >= MIN_MARGIN {
            let entry = (det.decision_margin(), det.center());
            if best[id].map_or(true, |(m, _)| entry.0 > m) {
                best[id] = Some(entry);
            }
        }
    }
    let mut out = [[0.0; 2]; 4];
    for (id, b) in best.iter().enumerate() {
        out[id] = (*b)?.1;
    }
    Some(out)
}

fn max_shift(a: &[[f64; 2]; 4], b: &[[f64; 2]; 4]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(p, q)| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt())
        .fold(0.0, f64::max)
}

/// Direct linear transform from 4 world(mm)->image(px) correspondences.
/// Returns row-major H with h33 = 1: [u v 1]^T ~ H [x y 1]^T.
fn homography(world: &[[f64; 2]; 4], img: &[[f64; 2]; 4]) -> Option<[f64; 9]> {
    let mut a = [[0f64; 9]; 8];
    for i in 0..4 {
        let [x, y] = world[i];
        let [u, v] = img[i];
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    // Gauss-Jordan with partial pivoting
    for col in 0..8 {
        let piv = (col..8).max_by(|&r, &s| a[r][col].abs().total_cmp(&a[s][col].abs()))?;
        if a[piv][col].abs() < 1e-9 {
            return None; // degenerate configuration
        }
        a.swap(col, piv);
        let d = a[col][col];
        for j in col..9 {
            a[col][j] /= d;
        }
        for r in 0..8 {
            if r != col && a[r][col] != 0.0 {
                let f = a[r][col];
                for j in col..9 {
                    a[r][j] -= f * a[col][j];
                }
            }
        }
    }
    Some([
        a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0,
    ])
}

/// Inverse-warp the camera frame into the metric top view.
fn warp(
    src: &[u32],
    sw: usize,
    sh: usize,
    h: &[f64; 9],
    px_per_mm: f64,
    out: &mut [u32],
    ow: usize,
    oh: usize,
) {
    for py in 0..oh {
        let ymm = (py as f64 + 0.5) / px_per_mm;
        let row = py * ow;
        for px in 0..ow {
            let xmm = (px as f64 + 0.5) / px_per_mm;
            let d = h[6] * xmm + h[7] * ymm + h[8];
            let u = (h[0] * xmm + h[1] * ymm + h[2]) / d;
            let v = (h[3] * xmm + h[4] * ymm + h[5]) / d;
            out[row + px] = bilinear(src, sw, sh, u, v);
        }
    }
}

fn bilinear(src: &[u32], w: usize, h: usize, x: f64, y: f64) -> u32 {
    let x0 = x.floor();
    let y0 = y.floor();
    if x0 < 0.0 || y0 < 0.0 || x0 as usize + 1 >= w || y0 as usize + 1 >= h {
        return 0; // outside the camera frame
    }
    let (xi, yi) = (x0 as usize, y0 as usize);
    let (fx, fy) = (x - x0, y - y0);
    let mut px = [0f64; 3];
    for (dy, wy) in [(0, 1.0 - fy), (1, fy)] {
        for (dx, wx) in [(0, 1.0 - fx), (1, fx)] {
            let s = src[(yi + dy) * w + xi + dx];
            let wgt = wx * wy;
            px[0] += ((s >> 16) & 0xff) as f64 * wgt;
            px[1] += ((s >> 8) & 0xff) as f64 * wgt;
            px[2] += (s & 0xff) as f64 * wgt;
        }
    }
    ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | px[2] as u32
}

/// Scale `src` into the top of `dst` (fit width, nearest neighbor); returns
/// the drawn height.
fn blit_fit(src: &[u32], sw: usize, sh: usize, dst: &mut [u32], dw: usize, dh: usize) -> usize {
    let scale = dw as f64 / sw as f64;
    let th = (((sh as f64) * scale) as usize).min(dh);
    for y in 0..th {
        let sy = ((y as f64 / scale) as usize).min(sh - 1);
        let row = sy * sw;
        let drow = y * dw;
        for x in 0..dw {
            let sx = ((x as f64 / scale) as usize).min(sw - 1);
            dst[drow + x] = src[row + sx];
        }
    }
    th
}

fn draw_border(buf: &mut [u32], w: usize, h: usize, color: u32) {
    for t in 0..3i64 {
        for x in 0..w as i64 {
            put_pixel(buf, w, h, x, t, color);
            put_pixel(buf, w, h, x, h as i64 - 1 - t, color);
        }
        for y in 0..h as i64 {
            put_pixel(buf, w, h, t, y, color);
            put_pixel(buf, w, h, w as i64 - 1 - t, y, color);
        }
    }
}

fn run_image(args: &Args, detector: &mut Detector, path: &str) -> Result<()> {
    let img = image::open(path)
        .with_context(|| format!("failed to open {path}"))?
        .to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut gray = vec![0u8; w * h];
    let mut rgb = vec![0u32; w * h];
    for (i, p) in img.pixels().enumerate() {
        let [r, g, b] = p.0;
        rgb[i] = u32::from_be_bytes([0, r, g, b]);
        gray[i] = ((77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8) as u8;
    }
    let detections = detect(detector, &gray, w, h);
    let centers = centers_of(&detections)
        .with_context(|| format!("need tags 0-3, found {} tag(s)", detections.len()))?;
    let world = [0, 1, 2, 3].map(|id| tag_world(id).unwrap());
    let hm = homography(&world, &centers).context("degenerate tag configuration")?;
    println!("homography (world mm -> image px): {hm:?}");

    let ow = (TABLE_W_MM * args.px_per_mm).round() as usize;
    let oh = (TABLE_H_MM * args.px_per_mm).round() as usize;
    let mut out = vec![0u32; ow * oh];
    warp(&rgb, w, h, &hm, args.px_per_mm, &mut out, ow, oh);

    let save = args.save.as_deref().unwrap_or("topview.png");
    save_frame(&out, ow, oh, save)?;
    println!("top view ({ow}x{oh} px, {} px/mm) saved to {save}", args.px_per_mm);
    Ok(())
}

fn run_camera(args: &Args, detector: &mut Detector) -> Result<()> {
    let (dev, fmt) = open_camera(&args.device, args.width, args.height, args.fourcc.as_deref())?;
    let (w, h) = (fmt.width as usize, fmt.height as usize);
    let ow = (TABLE_W_MM * args.px_per_mm).round() as usize;
    let oh = (TABLE_H_MM * args.px_per_mm).round() as usize;
    println!(
        "top view: {ow}x{oh} px at {} px/mm (table {TABLE_W_MM:.1}x{TABLE_H_MM:.1} mm)",
        args.px_per_mm
    );

    let mut window = if args.no_gui {
        None
    } else {
        match Window::new(
            "topview — calibrating (ESC/q to quit)",
            ow,
            oh,
            WindowOptions {
                resize: true,
                scale_mode: ScaleMode::AspectRatioStretch,
                ..WindowOptions::default()
            },
        ) {
            Ok(mut win) => {
                win.set_target_fps(60);
                Some(win)
            }
            Err(e) => {
                eprintln!("window creation failed ({e}); terminal output only");
                None
            }
        }
    };

    let mut stream = Stream::with_buffers(&dev, Type::VideoCapture, 4)?;
    let mut gray = vec![0u8; w * h];
    let mut rgb = vec![0u32; w * h];
    let mut out = vec![0u32; ow * oh];
    let world = [0, 1, 2, 3].map(|id| tag_world(id).unwrap());
    let mut state = State::Calibrating { prev: None, count: 0 };
    let start = Instant::now();
    let mut n: u64 = 0;
    let mut skipped: u64 = 0;

    loop {
        let (buf, meta) = stream.next()?;
        let broken = meta.flags.contains(Flags::ERROR);
        if !convert_frame(&fmt, buf, meta.bytesused, broken, &mut gray, &mut rgb, &mut skipped)? {
            continue;
        }
        n += 1;

        // while locked, detection only guards against the mat moving, so it
        // can be throttled; calibration needs it every frame
        let need_detect = match &state {
            State::Calibrating { .. } => true,
            State::Locked { .. } => {
                !args.once && (args.detect_every <= 1 || n % args.detect_every == 0)
            }
        };
        let detections = if need_detect {
            detect(detector, &gray, w, h)
        } else {
            Vec::new()
        };
        let centers = if need_detect { centers_of(&detections) } else { None };

        let mut jitter = f64::NAN;
        state = match state {
            State::Calibrating { prev, count } => match centers {
                Some(cur) => {
                    let count = match prev {
                        Some(p) => {
                            jitter = max_shift(&p, &cur);
                            if jitter <= args.stable_eps {
                                count + 1
                            } else {
                                1
                            }
                        }
                        None => 1,
                    };
                    if count >= args.stable_frames {
                        match homography(&world, &cur) {
                            Some(hm) => {
                                let fps = n as f64 / start.elapsed().as_secs_f64();
                                println!(
                                    "[frame {n}, {fps:.1} fps] homography locked from {count} \
                                     stable frames"
                                );
                                State::Locked { h: hm, anchor: cur }
                            }
                            None => {
                                eprintln!("degenerate tag configuration; retrying");
                                State::Calibrating { prev: Some(cur), count: 0 }
                            }
                        }
                    } else {
                        State::Calibrating { prev: Some(cur), count }
                    }
                }
                None => State::Calibrating { prev: None, count: 0 },
            },
            State::Locked { h: hm, anchor } => match centers {
                // tags visible somewhere else -> the mat (or camera) moved
                Some(cur) if max_shift(&anchor, &cur) > args.move_thresh => {
                    println!(
                        "[frame {n}] tags moved ({:.1} px) — recalibrating",
                        max_shift(&anchor, &cur)
                    );
                    State::Calibrating { prev: Some(cur), count: 1 }
                }
                // occluded or unchanged: keep the lock
                _ => State::Locked { h: hm, anchor },
            },
        };

        // render into the fixed-size output buffer: top view when locked
        // (green border), scaled camera + detections + progress while
        // calibrating (red border)
        let locked = matches!(state, State::Locked { .. });
        let mut seen = [false; 4];
        for det in &detections {
            if det.id() < 4 && det.decision_margin() >= MIN_MARGIN {
                seen[det.id()] = true;
            }
        }
        let n_seen = seen.iter().filter(|s| **s).count();
        if let State::Locked { h: hm, .. } = &state {
            warp(&rgb, w, h, hm, args.px_per_mm, &mut out, ow, oh);
            draw_border(&mut out, ow, oh, GREEN);
        } else {
            let prog = match &state {
                State::Calibrating { count, .. } => *count,
                _ => 0,
            };
            overlay(&mut rgb, w, h, &detections);
            out.fill(0x202020);
            let th = blit_fit(&rgb, w, h, &mut out, ow, oh);
            // status row: <tags seen>/4 left, <stable count>/<needed> right
            draw_number(&mut out, ow, oh, 8, th as i64 + 8, n_seen, 4, YELLOW);
            draw_number(
                &mut out,
                ow,
                oh,
                ow as i64 / 2,
                th as i64 + 8,
                prog as usize,
                4,
                GREEN,
            );
            draw_border(&mut out, ow, oh, RED);
        }
        if n % 60 == 0 {
            let fps = n as f64 / start.elapsed().as_secs_f64();
            if locked {
                println!("[frame {n}, {fps:.1} fps] topview");
            } else {
                let prog = match &state {
                    State::Calibrating { count, .. } => *count,
                    _ => 0,
                };
                println!(
                    "[frame {n}, {fps:.1} fps] calibrating: {n_seen}/4 tags, stable \
                     {prog}/{}, jitter {jitter:.1} px (eps {})",
                    args.stable_frames, args.stable_eps
                );
            }
        }

        let mut quit = args.frames > 0 && n >= args.frames;
        if let Some(win) = window.as_mut() {
            win.update_with_buffer(&out, ow, oh)?;
            if !win.is_open() || win.is_key_down(Key::Escape) || win.is_key_down(Key::Q) {
                quit = true;
            }
        }
        if quit {
            if let Some(save) = &args.save {
                if locked {
                    save_frame(&out, ow, oh, save)?;
                } else {
                    save_frame(&rgb, w, h, save)?;
                }
                println!("saved {save}");
            }
            return Ok(());
        }
    }
}
