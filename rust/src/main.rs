//! Native Rust + Apple Silicon Metal CLI for NeDO-Metal.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use serde::Serialize;
use tempfile::TempDir;

use nedo_metal_rs::gpu::GpuDevice;
use nedo_metal_rs::hanging_cloth::{
    HangingClothMetrics, simulate_hanging_cloth, validate_hanging_rollout,
};
use nedo_metal_rs::render::{ensure_ffmpeg_available, render_hanging_cloth, render_two_layers};
use nedo_metal_rs::scene::{DT, fetch_two_layers, hanging_cloth, load_two_layers_sequence};
use nedo_metal_rs::two_layers::{capture_first_step_network_inputs, run_two_layers};
use nedo_metal_rs::weights::{CheckpointWeights, default_checkpoint_path};

#[derive(Parser)]
#[command(
    name = "nedo-metal-rs",
    about = "Native Rust + Apple Silicon Metal port of Neural Deformable Optimizer (NeDO-Metal)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a cloth simulation demo and render an MP4 preview.
    Demo {
        #[command(subcommand)]
        scene: DemoScene,
    },
    /// Benchmark solver or isolated network wall time without loading or video encoding.
    Bench {
        #[command(subcommand)]
        target: BenchTarget,
    },
}

#[derive(Subcommand)]
enum DemoScene {
    /// Contact-free 17x17 hanging cloth sheet anchored at two corners.
    HangingCloth {
        #[arg(long, default_value = "outputs/hanging-cloth.mp4")]
        output: PathBuf,
        #[arg(long, default_value_t = 17)]
        grid_size: usize,
        #[arg(long, default_value_t = 300)]
        steps: usize,
        #[arg(long, default_value_t = 30)]
        iterations: usize,
    },
    /// Full two-layer jacket + dress stair-climbing sequence.
    TwoLayers {
        #[arg(long, default_value = "outputs/nedo-examples/two-layers")]
        data: PathBuf,
        #[arg(long, default_value = "outputs/two-layers.mp4")]
        output: PathBuf,
        #[arg(long, default_value_t = 5)]
        iterations: usize,
        #[arg(long)]
        steps: Option<usize>,
        #[arg(long)]
        rollout_dir: Option<PathBuf>,
        /// Allow reusing an existing --rollout-dir instead of failing.
        #[arg(long, default_value_t = false)]
        overwrite: bool,
    },
}

#[derive(Subcommand)]
enum BenchTarget {
    /// Replay the 5 real first-step garment network inputs and time isolated Metal inference.
    Network {
        #[arg(long, default_value = "outputs/nedo-examples/two-layers")]
        data: PathBuf,
        #[arg(long, default_value_t = 50)]
        runs: usize,
    },
    /// Time the two-layers Metal solver wall clock cleanly without loading or video encoding.
    TwoLayers {
        #[arg(long, default_value = "outputs/nedo-examples/two-layers")]
        data: PathBuf,
        #[arg(long)]
        steps: Option<usize>,
        #[arg(long, default_value_t = 5)]
        iterations: usize,
    },
}

#[derive(Serialize)]
struct HangingClothOutput {
    #[serde(flatten)]
    metrics: HangingClothMetrics,
    render_seconds: f64,
    output: String,
}

#[derive(Serialize)]
struct NetworkBenchOutput {
    device: String,
    vertices: usize,
    calls_per_sample: usize,
    samples: usize,
    median_ms_per_five_calls: f64,
    min_ms_per_five_calls: f64,
    max_ms_per_five_calls: f64,
}

fn validate_cli_args(cli: &Cli) -> Result<()> {
    match &cli.command {
        Commands::Demo { scene } => match scene {
            DemoScene::HangingCloth {
                grid_size,
                steps,
                iterations,
                ..
            } => {
                ensure!(*grid_size >= 2, "--grid-size must be >= 2");
                ensure!(*steps >= 1, "--steps must be >= 1");
                ensure!(*iterations >= 1, "--iterations must be >= 1");
                ensure_ffmpeg_available()?;
            }
            DemoScene::TwoLayers {
                iterations,
                steps,
                rollout_dir,
                overwrite,
                ..
            } => {
                ensure!(
                    *iterations == 5 || *iterations == 20,
                    "--iterations must be 5 or 20 (got {iterations})"
                );
                if let Some(s) = steps {
                    ensure!(*s >= 1, "--steps must be >= 1");
                }
                if let Some(rd) = rollout_dir
                    && rd.exists()
                    && !*overwrite
                {
                    bail!(
                        "--rollout-dir '{}' already exists (pass --overwrite to reuse)",
                        rd.display()
                    );
                }
                ensure_ffmpeg_available()?;
            }
        },
        Commands::Bench { target } => match target {
            BenchTarget::Network { runs, .. } => {
                ensure!(*runs >= 1, "--runs must be >= 1");
            }
            BenchTarget::TwoLayers {
                steps, iterations, ..
            } => {
                ensure!(
                    *iterations == 5 || *iterations == 20,
                    "--iterations must be 5 or 20 (got {iterations})"
                );
                if let Some(s) = steps {
                    ensure!(*s >= 1, "--steps must be >= 1");
                }
            }
        },
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Validate CLI flags and external tools (ffmpeg) before downloading data or touching GPU.
    validate_cli_args(&cli)?;

    let ckpt_path = default_checkpoint_path()?;
    let weights = CheckpointWeights::load(&ckpt_path)?;
    let mut gpu = GpuDevice::new()?;

    match cli.command {
        Commands::Demo { scene } => match scene {
            DemoScene::HangingCloth {
                output,
                grid_size,
                steps,
                iterations,
            } => {
                let cloth = hanging_cloth(grid_size)?;
                let (frames, elapsed) =
                    simulate_hanging_cloth(&mut gpu, &cloth, &weights, steps, iterations)?;
                let (drift, final_y, lowest_y) = validate_hanging_rollout(&frames, &cloth)?;
                let render_start = Instant::now();
                render_hanging_cloth(&frames, &cloth.faces, &cloth.pinned, &output)?;
                let render_seconds = render_start.elapsed().as_secs_f64();
                let out = HangingClothOutput {
                    metrics: HangingClothMetrics {
                        device: gpu.name(),
                        vertices: cloth.n_vertices,
                        steps,
                        dt: DT,
                        iterations_per_step: iterations,
                        simulation_seconds: elapsed,
                        max_pin_drift_m: drift,
                        final_center_of_mass_y_m: final_y,
                        lowest_center_of_mass_y_m: lowest_y,
                    },
                    render_seconds,
                    output: output.display().to_string(),
                };
                println!("{}", serde_json::to_string_pretty(&out)?);
            }
            DemoScene::TwoLayers {
                data,
                output,
                iterations,
                steps,
                rollout_dir,
                overwrite,
            } => {
                fetch_two_layers(&data)?;
                let scene = load_two_layers_sequence(&data)?;
                if let Some(parent) = output.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }

                // RAII temporary directory when --rollout-dir is not explicitly requested.
                let temp_holder: Option<TempDir>;
                let (dir, dir_overwrite) = if let Some(rd) = rollout_dir {
                    temp_holder = None;
                    (rd, overwrite)
                } else {
                    let parent = output
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| std::path::Path::new("."));
                    let tmp = TempDir::new_in(parent)
                        .context("Failed to create temporary rollout directory")?;
                    let path = tmp.path().join("rollout");
                    temp_holder = Some(tmp);
                    (path, false)
                };

                let report = run_two_layers(
                    &mut gpu,
                    &scene,
                    &weights,
                    Some(&dir),
                    iterations,
                    steps,
                    true,
                    dir_overwrite,
                )?;
                render_two_layers(&scene, &dir, &output)?;
                // Only drop temporary rollout after render succeeds.
                drop(temp_holder);

                println!("{}", serde_json::to_string_pretty(&report)?);
                println!("{}", output.display());
            }
        },
        Commands::Bench { target } => match target {
            BenchTarget::Network { data, runs } => {
                fetch_two_layers(&data)?;
                let scene = load_two_layers_sequence(&data)?;
                let (mut net, graph, pinned, samples) =
                    capture_first_step_network_inputs(&mut gpu, &scene, &weights)?;
                let mut update_out = gpu.alloc_zeroed::<f32>(scene.n_vertices * 3)?;
                let mut raw_out = gpu.alloc_zeroed::<f32>(scene.n_vertices * 3)?;
                let mut log_scale_out = gpu.alloc_zeroed::<f32>(3)?;

                // Warmup one full 5-call replay.
                for s in &samples {
                    net.forward_sync(
                        &gpu,
                        &s.gradient,
                        &s.prev_grad,
                        &s.prev_update,
                        &s.log_scale,
                        &pinned,
                        &graph,
                        &mut update_out,
                        &mut raw_out,
                        &mut log_scale_out,
                    )?;
                }

                let mut timings = Vec::with_capacity(runs);
                for _ in 0..runs {
                    let start = Instant::now();
                    for s in &samples {
                        net.forward_sync(
                            &gpu,
                            &s.gradient,
                            &s.prev_grad,
                            &s.prev_update,
                            &s.log_scale,
                            &pinned,
                            &graph,
                            &mut update_out,
                            &mut raw_out,
                            &mut log_scale_out,
                        )?;
                    }
                    timings.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                timings.sort_by(f64::total_cmp);
                let median = if runs % 2 == 1 {
                    timings[runs / 2]
                } else {
                    0.5 * (timings[runs / 2 - 1] + timings[runs / 2])
                };
                let report = NetworkBenchOutput {
                    device: gpu.name(),
                    vertices: scene.n_vertices,
                    calls_per_sample: samples.len(),
                    samples: runs,
                    median_ms_per_five_calls: median,
                    min_ms_per_five_calls: timings[0],
                    max_ms_per_five_calls: *timings.last().unwrap(),
                };
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            BenchTarget::TwoLayers {
                data,
                steps,
                iterations,
            } => {
                fetch_two_layers(&data)?;
                let scene = load_two_layers_sequence(&data)?;
                let report = run_two_layers(
                    &mut gpu, &scene, &weights, None, iterations, steps, false, false,
                )?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
        },
    }

    Ok(())
}
