use crate::features::{MelConfig, MelSpectrogram};
use anyhow::{Context, Result};
use candle_core::{Device, Tensor, D};
use candle_nn::{batch_norm, conv1d, linear, ops, BatchNorm, Conv1d, Linear, Module, VarBuilder};

/// 说话人嵌入配置
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    pub embedding_dim: usize,
    pub channels: Vec<usize>,
    pub segment_length: f32, // 秒
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        EmbeddingConfig {
            embedding_dim: 192,
            channels: vec![512, 512, 512, 1536],
            segment_length: 3.0,
        }
    }
}

/// TDNN (Time Delay Neural Network) 层
struct TdnnLayer {
    conv: Conv1d,
    bn: BatchNorm,
    dilation: usize,
}

impl TdnnLayer {
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        dilation: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let conv_config = candle_nn::Conv1dConfig {
            padding: (kernel_size - 1) * dilation / 2,
            dilation,
            groups: 1,
            stride: 1,
        };
        
        let conv = conv1d(in_channels, out_channels, kernel_size, conv_config, vb.pp("conv"))?;
        let bn = batch_norm(out_channels, 1e-5, vb.pp("bn"))?;
        
        Ok(TdnnLayer { conv, bn, dilation })
    }
    
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.conv.forward(x)?;
        let x = self.bn.forward_train(&x)?;
        x.relu().context("Tdnn Layner forward error")
    }
}

/// SE (Squeeze-and-Excitation) 模块
struct SeModule {
    fc1: Linear,
    fc2: Linear,
}

impl SeModule {
    fn new(channels: usize, reduction: usize, vb: VarBuilder) -> Result<Self> {
        let fc1 = linear(channels, channels / reduction, vb.pp("fc1"))?;
        let fc2 = linear(channels / reduction, channels, vb.pp("fc2"))?;
        
        Ok(SeModule { fc1, fc2 })
    }
    
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Global average pooling
        let squeeze = x.mean(D::Minus1)?;
        
        // Excitation
        let excitation = self.fc1.forward(&squeeze)?;
        let excitation = excitation.relu()?;
        let excitation = self.fc2.forward(&excitation)?;
        let excitation = ops::sigmoid(&excitation)?;
        
        // Scale
        let excitation = excitation.unsqueeze(D::Minus1)?;
        x.broadcast_mul(&excitation).context("SE Module forward error")
    }
}

/// 简化的 ECAPA-TDNN 模型
pub struct EcapaTdnn {
    config: EmbeddingConfig,
    mel_extractor: MelSpectrogram,
    
    // 网络层
    layer1: TdnnLayer,
    layer2: TdnnLayer,
    layer3: TdnnLayer,
    layer4: Conv1d,
    
    se1: SeModule,
    se2: SeModule,
    se3: SeModule,
    
    // 统计池化和输出
    fc: Linear,
    bn: BatchNorm,
}

impl EcapaTdnn {
    pub fn new(config: EmbeddingConfig, device: &Device) -> Result<Self> {
        let mel_config = MelConfig::default();
        let mel_extractor = MelSpectrogram::new(mel_config);
        
        // 创建模型 (这里使用随机初始化,实际应该加载预训练权重)
        let vb = VarBuilder::zeros(candle_core::DType::F32, device);
        
        let channels = &config.channels;
        
        let layer1 = TdnnLayer::new(80, channels[0], 5, 1, vb.pp("layer1"))?;
        let layer2 = TdnnLayer::new(channels[0], channels[1], 3, 2, vb.pp("layer2"))?;
        let layer3 = TdnnLayer::new(channels[1], channels[2], 3, 3, vb.pp("layer3"))?;
        
        let conv4_config = candle_nn::Conv1dConfig {
            padding: 0,
            dilation: 1,
            groups: 1,
            stride: 1,
        };
        let layer4 = conv1d(channels[2], channels[3], 1, conv4_config, vb.pp("layer4"))?;
        
        let se1 = SeModule::new(channels[0], 8, vb.pp("se1"))?;
        let se2 = SeModule::new(channels[1], 8, vb.pp("se2"))?;
        let se3 = SeModule::new(channels[2], 8, vb.pp("se3"))?;
        
        // 统计池化后的维度是 channels[3] * 2 (mean + std)
        let fc = linear(channels[3] * 2, config.embedding_dim, vb.pp("fc"))?;
        let bn = batch_norm(config.embedding_dim, 1e-5, vb.pp("bn"))?;
        
        Ok(EcapaTdnn {
            config,
            mel_extractor,
            layer1,
            layer2,
            layer3,
            layer4,
            se1,
            se2,
            se3,
            fc,
            bn,
        })
    }
    
    /// 从音频提取说话人嵌入
    pub fn extract_embedding(&self, audio: &[f32], device: &Device) -> Result<Vec<f32>> {
        // 提取 mel 特征
        let mut mel_features = self.mel_extractor.compute(audio);
        MelSpectrogram::normalize(&mut mel_features);
        
        // 转换为 tensor: [batch=1, channels=80, time]
        let n_frames = mel_features.len();
        let features_flat: Vec<f32> = (0..80)
            .flat_map(|mel_idx| {
                mel_features.iter().map(move |frame| frame[mel_idx])
            })
            .collect();
        
        let features = Tensor::from_vec(features_flat, (1, 80, n_frames), device)?;
        
        // 前向传播
        let embedding = self.forward(&features)?;
        
        // 转换为 Vec
        embedding.to_vec1::<f32>().context("Extract embedding to vec error")
    }
    
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Layer 1
        let x1 = self.layer1.forward(x)?;
        let x1 = self.se1.forward(&x1)?;
        
        // Layer 2
        let x2 = self.layer2.forward(&x1)?;
        let x2 = self.se2.forward(&x2)?;
        
        // Layer 3
        let x3 = self.layer3.forward(&x2)?;
        let x3 = self.se3.forward(&x3)?;
        
        // Concatenate
        let x = Tensor::cat(&[&x1, &x2, &x3], 1)?;
        
        // Layer 4
        let x = self.layer4.forward(&x)?;
        let x = x.relu()?;
        
        // 统计池化
        let mean = x.mean(D::Minus1)?;
        let var = x.var(D::Minus1)?;
        let std = var.sqrt()?;
        
        let stats = Tensor::cat(&[&mean, &std], 1)?;
        
        // 全连接层
        let embedding = self.fc.forward(&stats)?;
        let embedding = self.bn.forward_train(&embedding)?;
        
        // L2 归一化
        self.l2_normalize(&embedding)
    }
    
    fn l2_normalize(&self, x: &Tensor) -> Result<Tensor> {
        let norm = x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
        x.broadcast_div(&norm).context("L2 normalization error")
    }
}

/// 说话人嵌入提取器 (包装器)
pub struct SpeakerEmbedding {
    model: EcapaTdnn,
    device: Device,
}

impl SpeakerEmbedding {
    pub fn new(config: EmbeddingConfig) -> Result<Self> {
        let device = Device::cuda_if_available(0)?;
        let model = EcapaTdnn::new(config, &device)?;
        
        Ok(SpeakerEmbedding { model, device })
    }
    
    /// 从音频段提取嵌入
    pub fn extract(&self, audio: &[f32]) -> Result<Vec<f32>> {
        self.model.extract_embedding(audio, &self.device)
    }
    
    /// 批量提取嵌入
    pub fn extract_batch(&self, audio_segments: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        audio_segments
            .iter()
            .map(|segment| self.extract(segment))
            .collect()
    }
    
    /// 计算余弦相似度
    pub fn cosine_similarity(emb1: &[f32], emb2: &[f32]) -> f32 {
        assert_eq!(emb1.len(), emb2.len());
        
        let dot_product: f32 = emb1.iter()
            .zip(emb2.iter())
            .map(|(a, b)| a * b)
            .sum();
        
        let norm1: f32 = emb1.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm2: f32 = emb2.iter().map(|x| x * x).sum::<f32>().sqrt();
        
        if norm1 > 0.0 && norm2 > 0.0 {
            dot_product / (norm1 * norm2)
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_embedding_extraction() {
        let config = EmbeddingConfig::default();
        let device = Device::Cpu;
        
        let model = EcapaTdnn::new(config, &device).unwrap();
        
        // 创建测试音频 (3秒)
        let audio: Vec<f32> = (0..48000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin() * 0.1)
            .collect();
        
        let embedding = model.extract_embedding(&audio, &device).unwrap();
        
        assert_eq!(embedding.len(), 192);
        
        // 检查是否归一化
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 0.1);
    }
    
    #[test]
    fn test_cosine_similarity() {
        let emb1 = vec![1.0, 0.0, 0.0];
        let emb2 = vec![1.0, 0.0, 0.0];
        let emb3 = vec![0.0, 1.0, 0.0];
        
        let sim12 = SpeakerEmbedding::cosine_similarity(&emb1, &emb2);
        let sim13 = SpeakerEmbedding::cosine_similarity(&emb1, &emb3);
        
        assert!((sim12 - 1.0).abs() < 0.001);
        assert!((sim13 - 0.0).abs() < 0.001);
    }
}
