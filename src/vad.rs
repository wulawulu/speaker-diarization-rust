use crate::features::{MelConfig, MelSpectrogram};
use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use candle_nn::{linear, ops, Linear, Module, VarBuilder};
use std::collections::VecDeque;

/// 语音段
#[derive(Debug, Clone)]
pub struct SpeechSegment {
    pub start: f32,
    pub end: f32,
    pub confidence: f32,
}

/// VAD 配置
#[derive(Debug, Clone)]
pub struct VadConfig {
    pub energy_threshold: f32,
    pub min_speech_duration: f32,  // 秒
    pub min_silence_duration: f32, // 秒
    pub window_size: f32,          // 秒
    pub frame_shift: f32,          // 秒
}

impl Default for VadConfig {
    fn default() -> Self {
        VadConfig {
            energy_threshold: 0.02,
            min_speech_duration: 0.3,
            min_silence_duration: 0.3,
            window_size: 0.025,
            frame_shift: 0.010,
        }
    }
}

/// 简单的基于能量和频谱的 VAD
pub struct SimpleVad {
    config: VadConfig,
    mel_extractor: MelSpectrogram,
    sample_rate: u32,
}

impl SimpleVad {
    pub fn new(config: VadConfig) -> Self {
        let mel_config = MelConfig::default();
        let mel_extractor = MelSpectrogram::new(mel_config);
        
        SimpleVad {
            config,
            mel_extractor,
            sample_rate: 16000,
        }
    }
    
    /// 检测语音活动
    pub fn detect(&self, audio: &[f32]) -> Vec<SpeechSegment> {
        // 计算帧级别的能量
        let frame_energies = self.compute_frame_energies(audio);
        
        // 计算 mel 特征
        let mel_features = self.mel_extractor.compute(audio);
        
        // 计算帧级别的语音概率
        let speech_probs = self.compute_speech_probabilities(&frame_energies, &mel_features);
        
        // 平滑概率
        let smoothed_probs = self.smooth_probabilities(&speech_probs, 5);
        
        // 检测语音段
        let segments = self.detect_segments(&smoothed_probs);
        
        // 后处理:合并和过滤
        self.postprocess_segments(segments)
    }
    
    /// 计算每帧的能量
    fn compute_frame_energies(&self, audio: &[f32]) -> Vec<f32> {
        let hop_length = (self.config.frame_shift * self.sample_rate as f32) as usize;
        let frame_length = (self.config.window_size * self.sample_rate as f32) as usize;
        
        let n_frames = (audio.len() - frame_length) / hop_length + 1;
        let mut energies = Vec::with_capacity(n_frames);
        
        for i in 0..n_frames {
            let start = i * hop_length;
            let end = (start + frame_length).min(audio.len());
            
            let energy: f32 = audio[start..end]
                .iter()
                .map(|&s| s * s)
                .sum::<f32>() / (end - start) as f32;
            
            energies.push(energy.sqrt());
        }
        
        energies
    }
    
    /// 计算语音概率
    fn compute_speech_probabilities(&self, energies: &[f32], mel_features: &[Vec<f32>]) -> Vec<f32> {
        let n_frames = energies.len().min(mel_features.len());
        let mut probs = Vec::with_capacity(n_frames);
        
        // 计算能量的统计信息
        let mean_energy = energies.iter().sum::<f32>() / energies.len() as f32;
        let max_energy = energies.iter().cloned().fold(0.0f32, f32::max);
        
        for i in 0..n_frames {
            // 基于能量的概率
            let energy_prob = if max_energy > 0.0 {
                (energies[i] / max_energy).min(1.0)
            } else {
                0.0
            };
            
            // 基于频谱特征的概率
            let spectral_prob = self.compute_spectral_score(&mel_features[i]);
            
            // 组合概率
            let prob = 0.6 * energy_prob + 0.4 * spectral_prob;
            probs.push(prob);
        }
        
        probs
    }
    
    /// 计算频谱得分
    fn compute_spectral_score(&self, mel_frame: &[f32]) -> f32 {
        // 语音通常在中频段有更多能量
        let mid_freq_start = mel_frame.len() / 4;
        let mid_freq_end = 3 * mel_frame.len() / 4;
        
        let mid_energy: f32 = mel_frame[mid_freq_start..mid_freq_end].iter().sum();
        let total_energy: f32 = mel_frame.iter().sum();
        
        if total_energy > 0.0 {
            (mid_energy / total_energy).min(1.0)
        } else {
            0.0
        }
    }
    
    /// 平滑概率序列
    fn smooth_probabilities(&self, probs: &[f32], window: usize) -> Vec<f32> {
        let mut smoothed = Vec::with_capacity(probs.len());
        let half_window = window / 2;
        
        for i in 0..probs.len() {
            let start = i.saturating_sub(half_window);
            let end = (i + half_window + 1).min(probs.len());
            
            let avg = probs[start..end].iter().sum::<f32>() / (end - start) as f32;
            smoothed.push(avg);
        }
        
        smoothed
    }
    
    /// 检测语音段
    fn detect_segments(&self, probs: &[f32]) -> Vec<SpeechSegment> {
        let threshold = 0.5;
        let mut segments = Vec::new();
        
        let mut in_speech = false;
        let mut start_frame = 0;
        
        for (i, &prob) in probs.iter().enumerate() {
            if !in_speech && prob > threshold {
                // 开始语音段
                in_speech = true;
                start_frame = i;
            } else if in_speech && prob <= threshold {
                // 结束语音段
                in_speech = false;
                
                let start_time = start_frame as f32 * self.config.frame_shift;
                let end_time = i as f32 * self.config.frame_shift;
                let confidence = probs[start_frame..i].iter().sum::<f32>() / (i - start_frame) as f32;
                
                segments.push(SpeechSegment {
                    start: start_time,
                    end: end_time,
                    confidence,
                });
            }
        }
        
        // 处理最后一个段
        if in_speech {
            let start_time = start_frame as f32 * self.config.frame_shift;
            let end_time = probs.len() as f32 * self.config.frame_shift;
            let confidence = probs[start_frame..].iter().sum::<f32>() / (probs.len() - start_frame) as f32;
            
            segments.push(SpeechSegment {
                start: start_time,
                end: end_time,
                confidence,
            });
        }
        
        segments
    }
    
    /// 后处理:合并和过滤段
    fn postprocess_segments(&self, mut segments: Vec<SpeechSegment>) -> Vec<SpeechSegment> {
        if segments.is_empty() {
            return segments;
        }
        
        // 过滤太短的段
        segments.retain(|seg| seg.end - seg.start >= self.config.min_speech_duration);
        
        // 合并相邻的段
        let mut merged = Vec::new();
        let mut current = segments[0].clone();
        
        for segment in segments.iter().skip(1) {
            if segment.start - current.end < self.config.min_silence_duration {
                // 合并
                current.end = segment.end;
                current.confidence = (current.confidence + segment.confidence) / 2.0;
            } else {
                merged.push(current);
                current = segment.clone();
            }
        }
        merged.push(current);
        
        merged
    }
}

/// 基于神经网络的 VAD (简化版本)
pub struct NeuralVad {
    model: VadModel,
    mel_extractor: MelSpectrogram,
}

struct VadModel {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
}

impl VadModel {
    fn new(vb: VarBuilder) -> Result<Self> {
        let fc1 = linear(80, 128, vb.pp("fc1"))?;
        let fc2 = linear(128, 64, vb.pp("fc2"))?;
        let fc3 = linear(64, 1, vb.pp("fc3"))?;
        
        Ok(VadModel { fc1, fc2, fc3 })
    }
    
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.fc1.forward(x)?;
        let x = x.relu()?;
        let x = self.fc2.forward(&x)?;
        let x = x.relu()?;
        let x = self.fc3.forward(&x)?;
        ops::sigmoid(&x).context("vad model forward error")
    }
}

impl NeuralVad {
    pub fn new(device: &Device) -> Result<Self> {
        let mel_config = MelConfig::default();
        let mel_extractor = MelSpectrogram::new(mel_config);
        
        // 创建随机初始化的模型 (实际使用中应从预训练权重加载)
        let vb = VarBuilder::zeros(candle_core::DType::F32, device);
        let model = VadModel::new(vb)?;
        
        Ok(NeuralVad {
            model,
            mel_extractor,
        })
    }
    
    pub fn detect(&self, audio: &[f32], device: &Device) -> Result<Vec<SpeechSegment>> {
        // 提取特征
        let mut mel_features = self.mel_extractor.compute(audio);
        MelSpectrogram::normalize(&mut mel_features);
        
        // 转换为 tensor
        let n_frames = mel_features.len();
        let features_flat: Vec<f32> = mel_features.into_iter().flatten().collect();
        let features_tensor = Tensor::from_vec(features_flat, (n_frames, 80), device)?;
        
        // 推理
        let probs_tensor = self.model.forward(&features_tensor)?;
        let probs = probs_tensor.to_vec1::<f32>()?;
        
        // 转换为段
        let mut segments = Vec::new();
        let mut in_speech = false;
        let mut start_frame = 0;
        let frame_shift = 0.010; // 10ms
        
        for (i, &prob) in probs.iter().enumerate() {
            if !in_speech && prob > 0.5 {
                in_speech = true;
                start_frame = i;
            } else if in_speech && prob <= 0.5 {
                in_speech = false;
                segments.push(SpeechSegment {
                    start: start_frame as f32 * frame_shift,
                    end: i as f32 * frame_shift,
                    confidence: probs[start_frame..i].iter().sum::<f32>() / (i - start_frame) as f32,
                });
            }
        }
        
        Ok(segments)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_simple_vad() {
        let config = VadConfig::default();
        let vad = SimpleVad::new(config);
        
        // 创建测试信号:静音-语音-静音
        let mut signal = vec![0.0; 8000]; // 0.5秒静音
        signal.extend(vec![0.5; 16000]); // 1秒语音
        signal.extend(vec![0.0; 8000]);  // 0.5秒静音
        
        let segments = vad.detect(&signal);
        
        assert!(!segments.is_empty());
        // 应该检测到一个语音段
    }
}
