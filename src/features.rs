use anyhow::Result;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

/// Mel-spectrogram 配置
#[derive(Debug, Clone)]
pub struct MelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub fmin: f32,
    pub fmax: f32,
}

impl Default for MelConfig {
    fn default() -> Self {
        MelConfig {
            sample_rate: 16000,
            n_fft: 512,
            hop_length: 160,  // 10ms at 16kHz
            n_mels: 80,
            fmin: 0.0,
            fmax: 8000.0,
        }
    }
}

pub struct MelSpectrogram {
    config: MelConfig,
    mel_filterbank: Vec<Vec<f32>>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl MelSpectrogram {
    pub fn new(config: MelConfig) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(config.n_fft);
        
        let mel_filterbank = Self::create_mel_filterbank(&config);
        
        MelSpectrogram {
            config,
            mel_filterbank,
            fft,
        }
    }
    
    /// 创建 Mel 滤波器组
    fn create_mel_filterbank(config: &MelConfig) -> Vec<Vec<f32>> {
        let n_freqs = config.n_fft / 2 + 1;
        
        // Hz to Mel
        let mel_min = Self::hz_to_mel(config.fmin);
        let mel_max = Self::hz_to_mel(config.fmax);
        
        // 创建等间距的 Mel 点
        let mel_points: Vec<f32> = (0..=config.n_mels + 1)
            .map(|i| {
                mel_min + (mel_max - mel_min) * i as f32 / (config.n_mels + 1) as f32
            })
            .collect();
        
        // Mel to Hz
        let hz_points: Vec<f32> = mel_points.iter()
            .map(|&m| Self::mel_to_hz(m))
            .collect();
        
        // 转换为 FFT bin
        let bin_points: Vec<usize> = hz_points.iter()
            .map(|&hz| {
                ((config.n_fft + 1) as f32 * hz / config.sample_rate as f32).floor() as usize
            })
            .collect();
        
        // 创建滤波器
        let mut filterbank = vec![vec![0.0; n_freqs]; config.n_mels];
        
        for i in 0..config.n_mels {
            let left = bin_points[i];
            let center = bin_points[i + 1];
            let right = bin_points[i + 2];
            
            // 上升斜坡
            for j in left..center {
                if center > left {
                    filterbank[i][j] = (j - left) as f32 / (center - left) as f32;
                }
            }
            
            // 下降斜坡
            for j in center..right {
                if right > center {
                    filterbank[i][j] = (right - j) as f32 / (right - center) as f32;
                }
            }
        }
        
        filterbank
    }
    
    fn hz_to_mel(hz: f32) -> f32 {
        2595.0 * (1.0 + hz / 700.0).log10()
    }
    
    fn mel_to_hz(mel: f32) -> f32 {
        700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
    }
    
    /// 计算 mel-spectrogram
    pub fn compute(&self, signal: &[f32]) -> Vec<Vec<f32>> {
        let n_frames = (signal.len() - self.config.n_fft) / self.config.hop_length + 1;
        let mut mel_spec = vec![vec![0.0; self.config.n_mels]; n_frames];
        
        for (frame_idx, frame_start) in (0..signal.len())
            .step_by(self.config.hop_length)
            .take(n_frames)
            .enumerate()
        {
            let frame_end = (frame_start + self.config.n_fft).min(signal.len());
            let mut frame: Vec<f32> = signal[frame_start..frame_end].to_vec();
            
            // 补零
            frame.resize(self.config.n_fft, 0.0);
            
            // 加窗 (Hann window)
            for (i, sample) in frame.iter_mut().enumerate() {
                let window = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (self.config.n_fft - 1) as f32).cos();
                *sample *= window;
            }
            
            // FFT
            let mut spectrum = self.fft.make_output_vec();
            self.fft.process(&mut frame, &mut spectrum).ok();
            
            // 计算功率谱
            let power_spectrum: Vec<f32> = spectrum.iter()
                .map(|c| c.norm_sqr())
                .collect();
            
            // 应用 Mel 滤波器
            for (mel_idx, filter) in self.mel_filterbank.iter().enumerate() {
                let mel_energy: f32 = filter.iter()
                    .zip(power_spectrum.iter())
                    .map(|(f, p)| f * p)
                    .sum();
                
                // 对数压缩
                mel_spec[frame_idx][mel_idx] = (mel_energy + 1e-10).log10();
            }
        }
        
        mel_spec
    }
    
    /// 归一化特征
    pub fn normalize(features: &mut Vec<Vec<f32>>) {
        if features.is_empty() {
            return;
        }
        
        let n_mels = features[0].len();
        
        // 计算每个 mel bin 的均值和标准差
        for mel_idx in 0..n_mels {
            let values: Vec<f32> = features.iter()
                .map(|frame| frame[mel_idx])
                .collect();
            
            let mean = values.iter().sum::<f32>() / values.len() as f32;
            let variance = values.iter()
                .map(|&v| (v - mean).powi(2))
                .sum::<f32>() / values.len() as f32;
            let std = variance.sqrt();
            
            // 标准化
            for frame in features.iter_mut() {
                if std > 0.0 {
                    frame[mel_idx] = (frame[mel_idx] - mean) / std;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_mel_conversion() {
        let hz = 1000.0;
        let mel = MelSpectrogram::hz_to_mel(hz);
        let hz_back = MelSpectrogram::mel_to_hz(mel);
        
        assert!((hz - hz_back).abs() < 0.1);
    }
    
    #[test]
    fn test_mel_spectrogram() {
        let config = MelConfig::default();
        let mel_extractor = MelSpectrogram::new(config);
        
        // 创建测试信号 (1 秒 440Hz 正弦波)
        let signal: Vec<f32> = (0..16000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin())
            .collect();
        
        let mel_spec = mel_extractor.compute(&signal);
        
        assert!(!mel_spec.is_empty());
        assert_eq!(mel_spec[0].len(), 80);
    }
}
