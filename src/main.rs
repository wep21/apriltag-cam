use anyhow::{bail, Context, Result};
use apriltag::{Detection, Detector, Family, TagParams};
use apriltag_cam::{convert_frame, detect, gray_to_u32, open_camera, overlay, save_frame};
use clap::Parser;
use minifb::{Key, ScaleMode, Window, WindowOptions};
use std::time::Instant;
use v4l::buffer::{Flags, Type};
use v4l::io::mmap::Stream;
use v4l::io::traits::CaptureStream;

/// Detect AprilTag tag36h11 markers from a USB camera (V4L2) or an image file,
/// with a realtime overlay window.
#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// V4L2 device path
    #[arg(long, default_value = "/dev/video0")]
    device: String,

    /// Capture width
    #[arg(long, default_value_t = 640)]
    width: u32,

    /// Capture height
    #[arg(long, default_value_t = 480)]
    height: u32,

    /// Stop after N frames (0 = run until the window is closed / Ctrl-C)
    #[arg(long, default_value_t = 0)]
    frames: u64,

    /// Force the pixel format (e.g. YUYV, MJPG); default: auto-select.
    #[arg(long)]
    fourcc: Option<String>,

    /// Disable the realtime window (terminal output only)
    #[arg(long)]
    no_gui: bool,

    /// Detect on a single image file instead of the camera
    #[arg(long)]
    image: Option<String>,

    /// Save the final annotated frame (or the annotated image in --image mode)
    #[arg(long)]
    save: Option<String>,

    /// Quad decimation (higher = faster, less accurate)
    #[arg(long, default_value_t = 2.0)]
    decimate: f32,

    /// Tag size in meters (black square edge; the printed tags are 50 mm)
    #[arg(long, default_value_t = 0.05)]
    tag_size: f64,

    /// Camera intrinsics in pixels; give all four to enable pose estimation
    #[arg(long)]
    fx: Option<f64>,
    #[arg(long)]
    fy: Option<f64>,
    #[arg(long)]
    cx: Option<f64>,
    #[arg(long)]
    cy: Option<f64>,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let mut detector = Detector::builder()
        .add_family_bits(Family::tag_36h11(), 2)
        .build()?;
    detector.set_decimation(args.decimate);

    let tag_params = match (args.fx, args.fy, args.cx, args.cy) {
        (Some(fx), Some(fy), Some(cx), Some(cy)) => Some(TagParams {
            tagsize: args.tag_size,
            fx,
            fy,
            cx,
            cy,
        }),
        (None, None, None, None) => None,
        _ => bail!("--fx, --fy, --cx, --cy must be given together"),
    };

    match &args.image {
        Some(path) => run_image(&args, &mut detector, tag_params.as_ref(), path),
        None => run_camera(&args, &mut detector, tag_params.as_ref()),
    }
}

fn run_image(
    args: &Args,
    detector: &mut Detector,
    tag_params: Option<&TagParams>,
    path: &str,
) -> Result<()> {
    let gray_img = image::open(path)
        .with_context(|| format!("failed to open {path}"))?
        .to_luma8();
    let (w, h) = (gray_img.width() as usize, gray_img.height() as usize);
    let gray = gray_img.as_raw();
    let detections = detect(detector, gray, w, h);
    println!("{path}: {} tag(s)", detections.len());
    report(&detections, tag_params);
    if let Some(out) = &args.save {
        let mut rgb: Vec<u32> = gray.iter().map(|&v| gray_to_u32(v)).collect();
        overlay(&mut rgb, w, h, &detections);
        save_frame(&rgb, w, h, out)?;
        println!("annotated image saved to {out}");
    }
    Ok(())
}

fn run_camera(
    args: &Args,
    detector: &mut Detector,
    tag_params: Option<&TagParams>,
) -> Result<()> {
    let (dev, fmt) = open_camera(&args.device, args.width, args.height, args.fourcc.as_deref())?;
    let (w, h) = (fmt.width as usize, fmt.height as usize);

    let mut window = if args.no_gui {
        None
    } else {
        // keep the window itself no wider than 1600px; the buffer is scaled into it
        let (win_w, win_h) = if w > 1600 {
            (1600, h * 1600 / w)
        } else {
            (w, h)
        };
        match Window::new(
            "apriltag-cam — tag36h11 (ESC/q to quit)",
            win_w,
            win_h,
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
                eprintln!("window creation failed ({e}); falling back to terminal output");
                None
            }
        }
    };

    let mut stream = Stream::with_buffers(&dev, Type::VideoCapture, 4)?;
    let mut gray = vec![0u8; w * h];
    let mut rgb = vec![0u32; w * h];
    let start = Instant::now();
    let mut n: u64 = 0;
    let mut skipped: u64 = 0;
    let mut last_ids: Vec<usize> = Vec::new();

    loop {
        let (buf, meta) = stream.next()?;
        let broken = meta.flags.contains(Flags::ERROR);
        if !convert_frame(&fmt, buf, meta.bytesused, broken, &mut gray, &mut rgb, &mut skipped)? {
            continue;
        }

        n += 1;
        let detections = detect(detector, &gray, w, h);
        overlay(&mut rgb, w, h, &detections);

        // log to the terminal when the set of visible tags changes
        let ids: Vec<usize> = detections.iter().map(|d| d.id()).collect();
        if ids != last_ids {
            let fps = n as f64 / start.elapsed().as_secs_f64();
            println!("[frame {n}, {fps:.1} fps] {} tag(s)", detections.len());
            report(&detections, tag_params);
            last_ids = ids;
        }

        let mut quit = args.frames > 0 && n >= args.frames;
        if let Some(win) = window.as_mut() {
            win.update_with_buffer(&rgb, w, h)?;
            if !win.is_open() || win.is_key_down(Key::Escape) || win.is_key_down(Key::Q) {
                quit = true;
            }
        }
        if quit {
            if let Some(out) = &args.save {
                save_frame(&rgb, w, h, out)?;
                println!("annotated frame saved to {out}");
            }
            return Ok(());
        }
    }
}

fn report(detections: &[Detection], tag_params: Option<&TagParams>) {
    for det in detections {
        let [cx, cy] = det.center();
        print!(
            "  id={} hamming={} margin={:.1} center=({cx:.1},{cy:.1})",
            det.id(),
            det.hamming(),
            det.decision_margin()
        );
        if let Some(params) = tag_params {
            if let Some(pose) = det.estimate_tag_pose(params) {
                let t = pose.translation();
                let [x, y, z]: [f64; 3] = t.data().try_into().expect("3x1 translation");
                let dist = (x * x + y * y + z * z).sqrt();
                print!(" t=({x:.3},{y:.3},{z:.3})m dist={dist:.3}m");
            }
        }
        println!();
    }
}
