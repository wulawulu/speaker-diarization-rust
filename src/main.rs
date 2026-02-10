use anyhow::Result;
use clap::Parser;
use speaker_diarization_rust::{Audio, DiarizationConfig, DiarizationPipeline};
use std::fs;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Input audio file (WAV format)
    #[arg(short, long)]
    input: PathBuf,
    
    /// Output file for diarization results
    #[arg(short, long)]
    output: Option<PathBuf>,
    
    /// Output format: rttm or json
    #[arg(short, long, default_value = "rttm")]
    format: String,
    
    /// Minimum number of speakers
    #[arg(long)]
    min_speakers: Option<usize>,
    
    /// Maximum number of speakers
    #[arg(long)]
    max_speakers: Option<usize>,
    
    /// Clustering threshold (0.0-1.0)
    #[arg(long, default_value = "0.7")]
    threshold: f32,
    
    /// Verbose output
    #[arg(short, long)]
    verbose: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    
    // 打印欢迎信息
    println!("======================================");
    println!("  Speaker Diarization System (Rust)");
    println!("======================================
");
    
    // 加载音频
    println!("Loading audio file: {}", args.input.display());
    let mut audio = Audio::from_wav(&args.input)?;
    audio.normalize();
    
    println!("  Duration: {:.2}s", audio.duration_seconds);
    println!("  Sample rate: {} Hz", audio.sample_rate);
    println!("  Samples: {}
", audio.samples.len());
    
    // 创建配置
    let mut config = DiarizationConfig::default();
    config.min_speakers = args.min_speakers;
    config.max_speakers = args.max_speakers;
    config.clustering_threshold = args.threshold;
    
    if args.verbose {
        println!("Configuration:");
        println!("  Min speakers: {:?}", config.min_speakers);
        println!("  Max speakers: {:?}", config.max_speakers);
        println!("  Clustering threshold: {:.2}
", config.clustering_threshold);
    }
    
    // 创建 pipeline
    println!("Initializing diarization pipeline...");
    let pipeline = DiarizationPipeline::new(config)?;
    
    // 处理音频
    println!("
Processing audio...
");
    let segments = pipeline.process(&audio)?;
    
    // 打印统计信息
    println!("
Diarization complete!");
    println!("  Total segments: {}", segments.len());
    pipeline.print_statistics(&segments);
    
    // 保存结果
    if let Some(output_path) = args.output {
        println!("
Saving results to: {}", output_path.display());
        
        let content = match args.format.as_str() {
            "rttm" => {
                let file_id = args.input
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("audio");
                pipeline.export_rttm(&segments, file_id)
            }
            "json" => pipeline.export_json(&segments)?,
            _ => {
                eprintln!("Unknown format: {}. Using RTTM.", args.format);
                let file_id = args.input
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("audio");
                pipeline.export_rttm(&segments, file_id)
            }
        };
        
        fs::write(&output_path, content)?;
        println!("  Results saved successfully!");
    } else {
        // 打印结果到标准输出
        println!("
Diarization Results:");
        println!("{:-<70}", "");
        for segment in &segments {
            println!(
                "{:10} | {:7.2}s - {:7.2}s | Duration: {:6.2}s | Confidence: {:.2}",
                segment.speaker,
                segment.start,
                segment.end,
                segment.end - segment.start,
                segment.confidence
            );
        }
    }
    
    println!("
Done!");
    
    Ok(())
}
