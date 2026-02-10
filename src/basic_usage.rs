use anyhow::Result;
use speaker_diarization_rust::{Audio, DiarizationConfig, DiarizationPipeline};

fn main() -> Result<()> {
    println!("=== Speaker Diarization Example ===
");
    
    // 1. 加载音频
    println!("Step 1: Loading audio...");
    let mut audio = Audio::from_wav("test_audio.wav")?;
    audio.normalize();
    
    println!("  ✓ Audio loaded");
    println!("    Duration: {:.2}s", audio.duration_seconds);
    println!("    Sample rate: {} Hz
", audio.sample_rate);
    
    // 2. 创建配置
    println!("Step 2: Creating configuration...");
    let mut config = DiarizationConfig::default();
    
    // 可选:自定义配置
    config.max_speakers = Some(3);
    config.clustering_threshold = 0.6;
    
    println!("  ✓ Configuration created");
    println!("    Max speakers: {:?}", config.max_speakers);
    println!("    Clustering threshold: {:.2}
", config.clustering_threshold);
    
    // 3. 初始化 pipeline
    println!("Step 3: Initializing pipeline...");
    let pipeline = DiarizationPipeline::new(config)?;
    println!("  ✓ Pipeline initialized
");
    
    // 4. 处理音频
    println!("Step 4: Processing audio...");
    println!("{}", "=".repeat(50));
    let segments = pipeline.process(&audio)?;
    println!("{}", "=".repeat(50));
    
    println!("
  ✓ Processing complete!");
    println!("    Found {} segments
", segments.len());
    
    // 5. 显示结果
    println!("Step 5: Results
");
    println!("{:-<80}", "");
    println!("{:<12} | {:>10} | {:>10} | {:>12} | {:>10}",
             "Speaker", "Start (s)", "End (s)", "Duration (s)", "Confidence");
    println!("{:-<80}", "");
    
    for segment in &segments {
        println!("{:<12} | {:>10.2} | {:>10.2} | {:>12.2} | {:>10.2}",
                 segment.speaker,
                 segment.start,
                 segment.end,
                 segment.end - segment.start,
                 segment.confidence);
    }
    println!("{:-<80}", "");
    
    // 6. 统计信息
    println!("
Step 6: Statistics");
    pipeline.print_statistics(&segments);
    
    // 7. 导出结果
    println!("
Step 7: Exporting results...");
    
    // RTTM 格式
    let rttm = pipeline.export_rttm(&segments, "test_audio");
    std::fs::write("output.rttm", rttm)?;
    println!("  ✓ RTTM saved to: output.rttm");
    
    // JSON 格式
    let json = pipeline.export_json(&segments)?;
    std::fs::write("output.json", json)?;
    println!("  ✓ JSON saved to: output.json");
    
    println!("
=== Complete! ===");
    
    Ok(())
}
