use hound::{WavSpec, WavWriter};
use std::f32::consts::PI;
use std::path::Path;

/// 生成测试音频文件
pub fn generate_test_audio<P: AsRef<Path>>(path: P) -> std::io::Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    
    let mut writer = WavWriter::create(path, spec)?;
    
    // 生成模拟的多说话人音频
    // 说话人 1: 440Hz (A4)
    // 说话人 2: 554Hz (C#5)
    
    let duration_per_speaker = 2.0; // 秒
    let silence_duration = 0.5; // 秒
    let sample_rate = 16000;
    
    // 说话人 1
    generate_tone(&mut writer, 440.0, duration_per_speaker, sample_rate, 0.3)?;
    
    // 静音
    generate_silence(&mut writer, silence_duration, sample_rate)?;
    
    // 说话人 2
    generate_tone(&mut writer, 554.0, duration_per_speaker, sample_rate, 0.3)?;
    
    // 静音
    generate_silence(&mut writer, silence_duration, sample_rate)?;
    
    // 说话人 1 再次
    generate_tone(&mut writer, 440.0, duration_per_speaker, sample_rate, 0.3)?;
    
    // 静音
    generate_silence(&mut writer, silence_duration, sample_rate)?;
    
    // 说话人 2 再次
    generate_tone(&mut writer, 554.0, duration_per_speaker, sample_rate, 0.3)?;
    
    writer.finalize()?;
    
    Ok(())
}

fn generate_tone(
    writer: &mut WavWriter<std::io::BufWriter<std::fs::File>>,
    frequency: f32,
    duration: f32,
    sample_rate: u32,
    amplitude: f32,
) -> std::io::Result<()> {
    let n_samples = (duration * sample_rate as f32) as usize;
    
    for i in 0..n_samples {
        let t = i as f32 / sample_rate as f32;
        let sample = (2.0 * PI * frequency * t).sin() * amplitude;
        
        // 添加一些变化使其更像语音
        let modulation = (2.0 * PI * 5.0 * t).sin() * 0.3 + 0.7;
        let final_sample = sample * modulation;
        
        let amplitude_i16 = (final_sample * i16::MAX as f32) as i16;
        writer.write_sample(amplitude_i16)?;
    }
    
    Ok(())
}

fn generate_silence(
    writer: &mut WavWriter<std::io::BufWriter<std::fs::File>>,
    duration: f32,
    sample_rate: u32,
) -> std::io::Result<()> {
    let n_samples = (duration * sample_rate as f32) as usize;
    
    for _ in 0..n_samples {
        writer.write_sample(0i16)?;
    }
    
    Ok(())
}

fn main() -> std::io::Result<()> {
    println!("Generating test audio file...");
    generate_test_audio("test_audio.wav")?;
    println!("Test audio generated: test_audio.wav");
    println!("  Duration: ~10 seconds");
    println!("  2 speakers alternating");
    
    Ok(())
}
