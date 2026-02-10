use anyhow::{Context, Result};
use hound::{WavReader, WavSpec};
use rubato::{FftFixedInOut, Resampler};
use std::path::Path;

/// 音频配置
pub const SAMPLE_RATE: u32 = 16000;
pub const CHANNELS: u16 = 1;

/// 音频数据结构
#[derive(Debug, Clone)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub duration_seconds: f32,
}

impl Audio {
    /// 从 WAV 文件加载音频
    pub fn from_wav<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut reader = WavReader::open(path.as_ref())
            .context("Failed to open WAV file")?;
        
        let spec = reader.spec();
        let duration = reader.duration() as f32 / spec.sample_rate as f32;
        
        // 读取样本
        let samples: Vec<f32> = match spec.bits_per_sample {
            16 => reader
                .samples::<i16>()
                .map(|s| s.unwrap() as f32 / i16::MAX as f32)
                .collect(),
            32 => reader
                .samples::<i32>()
                .map(|s| s.unwrap() as f32 / i32::MAX as f32)
                .collect(),
            _ => anyhow::bail!("Unsupported bits per sample: {}", spec.bits_per_sample),
        };
        
        let mut audio = Audio {
            samples,
            sample_rate: spec.sample_rate,
            duration_seconds: duration,
        };
        
        // 转换为单声道
        if spec.channels > 1 {
            audio = audio.to_mono(spec.channels);
        }
        
        // 重采样到 16kHz
        if spec.sample_rate != SAMPLE_RATE {
            audio = audio.resample(SAMPLE_RATE)?;
        }
        
        Ok(audio)
    }
    
    /// 转换为单声道
    fn to_mono(self, channels: u16) -> Self {
        let mono_samples: Vec<f32> = self
            .samples
            .chunks(channels as usize)
            .map(|chunk| chunk.iter().sum::<f32>() / channels as f32)
            .collect();
        
        Audio {
            samples: mono_samples,
            sample_rate: self.sample_rate,
            duration_seconds: self.duration_seconds,
        }
    }
    
    /// 重采样
    fn resample(self, target_rate: u32) -> Result<Self> {
        if self.sample_rate == target_rate {
            return Ok(self);
        }
        
        let ratio = target_rate as f64 / self.sample_rate as f64;
        let chunk_size = 1024;
        
        let mut resampler = FftFixedInOut::<f32>::new(
            self.sample_rate as usize,
            target_rate as usize,
            chunk_size,
            1, // mono
        )?;
        
        let mut output = Vec::new();
        let mut input_frames = self.samples.chunks(chunk_size);
        
        loop {
            let chunk: Vec<f32> = input_frames
                .next()
                .map(|c| c.to_vec())
                .unwrap_or_else(|| vec![0.0; chunk_size]);
            
            if chunk.iter().all(|&s| s == 0.0) && chunk.len() == chunk_size {
                break;
            }
            
            let waves_in = vec![chunk];
            if let Ok(waves_out) = resampler.process(&waves_in, None) {
                output.extend(&waves_out[0]);
            }
        }
        
        let duration = output.len() as f32 / target_rate as f32;
        
        Ok(Audio {
            samples: output,
            sample_rate: target_rate,
            duration_seconds: duration,
        })
    }
    
    /// 归一化音频
    pub fn normalize(&mut self) {
        let max_val = self.samples.iter()
            .map(|&s| s.abs())
            .fold(0.0f32, f32::max);
        
        if max_val > 0.0 {
            for sample in &mut self.samples {
                *sample /= max_val;
            }
        }
    }
    
    /// 提取音频片段
    pub fn slice(&self, start_sec: f32, end_sec: f32) -> Vec<f32> {
        let start_sample = (start_sec * self.sample_rate as f32) as usize;
        let end_sample = (end_sec * self.sample_rate as f32) as usize;
        
        let start = start_sample.min(self.samples.len());
        let end = end_sample.min(self.samples.len());
        
        self.samples[start..end].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_normalize() {
        let mut audio = Audio {
            samples: vec![0.5, -1.0, 0.25],
            sample_rate: 16000,
            duration_seconds: 0.0001875,
        };
        
        audio.normalize();
        
        assert!(audio.samples.iter().all(|&s| s.abs() <= 1.0));
        assert!((audio.samples[1] - (-1.0)).abs() < 0.001);
    }
}
