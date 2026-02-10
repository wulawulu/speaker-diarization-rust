/// 高级示例:展示如何扩展和自定义 speaker diarization 系统
use anyhow::Result;
use speaker_diarization_rust::{
    Audio, DiarizationConfig, DiarizationPipeline, VadConfig, EmbeddingConfig,
};

fn main() -> Result<()> {
    println!("=== Advanced Speaker Diarization Example ===
");
    
    // 示例 1: 自定义 VAD 配置
    println!("Example 1: Custom VAD Configuration");
    println!("{}", "-".repeat(50));
    
    let mut vad_config = VadConfig::default();
    vad_config.energy_threshold = 0.01;  // 更敏感的检测
    vad_config.min_speech_duration = 0.5; // 更长的最小语音段
    vad_config.min_silence_duration = 0.2; // 更短的最小静音段
    
    println!("VAD Config:");
    println!("  Energy threshold: {}", vad_config.energy_threshold);
    println!("  Min speech duration: {}s", vad_config.min_speech_duration);
    println!("  Min silence duration: {}s
", vad_config.min_silence_duration);
    
    // 示例 2: 自定义嵌入配置
    println!("Example 2: Custom Embedding Configuration");
    println!("{}", "-".repeat(50));
    
    let mut embedding_config = EmbeddingConfig::default();
    embedding_config.embedding_dim = 256; // 更高维度的嵌入
    embedding_config.segment_length = 2.0; // 更短的段长度
    
    println!("Embedding Config:");
    println!("  Embedding dimension: {}", embedding_config.embedding_dim);
    println!("  Segment length: {}s
", embedding_config.segment_length);
    
    // 示例 3: 完整的自定义 pipeline
    println!("Example 3: Full Custom Pipeline");
    println!("{}", "-".repeat(50));
    
    let config = DiarizationConfig {
        vad_config,
        embedding_config,
        min_speakers: Some(2),
        max_speakers: Some(5),
        embedding_window: 2.0,
        embedding_step: 1.0,
        clustering_threshold: 0.65,
    };
    
    println!("Pipeline Config:");
    println!("  Min speakers: {:?}", config.min_speakers);
    println!("  Max speakers: {:?}", config.max_speakers);
    println!("  Embedding window: {}s", config.embedding_window);
    println!("  Embedding step: {}s", config.embedding_step);
    println!("  Clustering threshold: {}
", config.clustering_threshold);
    
    // 示例 4: 批量处理多个文件
    println!("Example 4: Batch Processing");
    println!("{}", "-".repeat(50));
    
    let audio_files = vec!["audio1.wav", "audio2.wav", "audio3.wav"];
    
    for (idx, file) in audio_files.iter().enumerate() {
        println!("
Processing file {} of {}: {}", idx + 1, audio_files.len(), file);
        
        // 这里只是示例,实际文件可能不存在
        match Audio::from_wav(file) {
            Ok(mut audio) => {
                audio.normalize();
                let pipeline = DiarizationPipeline::new(config.clone())?;
                
                match pipeline.process(&audio) {
                    Ok(segments) => {
                        println!("  ✓ Found {} segments", segments.len());
                        
                        // 保存结果
                        let output_file = format!("output_{}.rttm", idx);
                        let rttm = pipeline.export_rttm(&segments, &format!("audio{}", idx));
                        std::fs::write(&output_file, rttm)?;
                        println!("  ✓ Saved to {}", output_file);
                    }
                    Err(e) => println!("  ✗ Error processing: {}", e),
                }
            }
            Err(e) => println!("  ✗ Error loading audio: {} (file may not exist)", e),
        }
    }
    
    // 示例 5: 实时处理模拟
    println!("
Example 5: Simulated Real-time Processing");
    println!("{}", "-".repeat(50));
    
    println!("Real-time processing would involve:");
    println!("  1. Buffering incoming audio chunks");
    println!("  2. Running VAD on each chunk");
    println!("  3. Extracting embeddings from speech segments");
    println!("  4. Incrementally updating speaker clusters");
    println!("  5. Outputting results as they become available");
    println!("
This requires streaming API which is not shown in this example.");
    
    // 示例 6: 性能优化建议
    println!("
Example 6: Performance Optimization Tips");
    println!("{}", "-".repeat(50));
    
    println!("For better performance:");
    println!("  1. Use GPU acceleration:");
    println!("     let device = Device::cuda_if_available(0)?;");
    println!("
  2. Batch process embeddings:");
    println!("     Extract embeddings for multiple segments at once");
    println!("
  3. Use parallel processing:");
    println!("     Process multiple files concurrently with rayon");
    println!("
  4. Optimize audio loading:");
    println!("     Use memory-mapped files for large audio files");
    println!("
  5. Tune hyperparameters:");
    println!("     Adjust embedding_window and embedding_step");
    
    // 示例 7: 质量评估
    println!("
Example 7: Quality Evaluation");
    println!("{}", "-".repeat(50));
    
    println!("To evaluate diarization quality:");
    println!("  1. Compare with ground truth (RTTM format)");
    println!("  2. Calculate DER (Diarization Error Rate):");
    println!("     DER = (False Alarm + Missed Speech + Speaker Error) / Total");
    println!("  3. Use metrics:");
    println!("     - Precision/Recall for speaker detection");
    println!("     - Purity for clustering quality");
    println!("     - Coverage for completeness");
    
    // 示例 8: 错误处理和调试
    println!("
Example 8: Error Handling");
    println!("{}", "-".repeat(50));
    
    match Audio::from_wav("nonexistent.wav") {
        Ok(_) => println!("File loaded successfully"),
        Err(e) => println!("Expected error: {} ✓", e),
    }
    
    println!("
Debugging tips:");
    println!("  1. Check VAD output: Are speech segments detected correctly?");
    println!("  2. Visualize embeddings: Use t-SNE or PCA");
    println!("  3. Verify clustering: Check if speakers are separated");
    println!("  4. Inspect intermediate outputs at each step");
    
    println!("
=== Advanced Examples Complete! ===");
    
    Ok(())
}
