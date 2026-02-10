# 开发指南

本文档面向想要理解、修改或扩展此 speaker diarization 系统的开发者。

## 架构概览

### 模块结构

```
src/
├── audio.rs         # 音频 I/O 和预处理
├── features.rs      # 声学特征提取
├── vad.rs          # 语音活动检测
├── embedding.rs    # 说话人嵌入提取
├── clustering.rs   # 聚类算法
├── pipeline.rs     # 完整的处理流程
├── lib.rs          # 库接口
└── main.rs         # CLI 应用
```

### 数据流

```
Audio File (.wav)
    ↓
[audio.rs] → Audio struct
    ↓
[features.rs] → Mel-Spectrogram
    ↓
[vad.rs] → Speech Segments
    ↓
[embedding.rs] → Speaker Embeddings
    ↓
[clustering.rs] → Speaker Labels
    ↓
[pipeline.rs] → Diarization Segments
    ↓
Output (RTTM/JSON)
```

## 核心概念

### 1. 音频处理 (audio.rs)

**关键函数:**
- `Audio::from_wav()`: 加载 WAV 文件
- `Audio::resample()`: 重采样到目标采样率
- `Audio::normalize()`: 归一化幅度
- `Audio::slice()`: 提取音频片段

**设计原则:**
- 所有音频统一为 16kHz 单声道
- 使用 f32 表示样本 (-1.0 到 1.0)
- 支持任意采样率输入,自动重采样

**扩展点:**
- 添加更多音频格式支持 (MP3, FLAC, etc.)
- 实现音频增强 (降噪, 均衡)
- 添加流式音频处理

### 2. 特征提取 (features.rs)

**关键组件:**
- `MelSpectrogram`: Mel 频谱图提取器
- `MelConfig`: 特征提取配置

**算法细节:**
1. 短时傅里叶变换 (STFT)
2. Mel 滤波器组应用
3. 对数压缩
4. 标准化

**参数调优:**
```rust
MelConfig {
    n_fft: 512,        // FFT 窗口大小
    hop_length: 160,   // 帧移 (10ms @ 16kHz)
    n_mels: 80,        // Mel 频带数量
    fmin: 0.0,         // 最小频率
    fmax: 8000.0,      // 最大频率 (Nyquist)
}
```

**扩展点:**
- 添加其他特征类型 (MFCC, GFCC)
- 实现增量特征 (delta, delta-delta)
- 添加特征增强 (CMVN, etc.)

### 3. VAD (vad.rs)

**两种实现:**

#### SimpleVad (基于能量)
- 快速,轻量
- 基于能量和频谱特征
- 适合资源受限环境

#### NeuralVad (基于神经网络)
- 更准确
- 需要预训练模型
- 可检测更复杂的语音模式

**关键算法:**
```rust
语音概率 = 0.6 * 能量得分 + 0.4 * 频谱得分
```

**后处理:**
1. 平滑概率序列
2. 阈值化
3. 合并短段
4. 过滤噪音

**扩展点:**
- 加载预训练 VAD 模型
- 实现重叠语音检测
- 添加自适应阈值

### 4. 说话人嵌入 (embedding.rs)

**架构: 简化的 ECAPA-TDNN**

```
Input (Mel-Spec)
    ↓
TDNN Layer 1 (512 channels, dilation=1)
    ↓
SE Module 1
    ↓
TDNN Layer 2 (512 channels, dilation=2)
    ↓
SE Module 2
    ↓
TDNN Layer 3 (512 channels, dilation=3)
    ↓
SE Module 3
    ↓
Concatenation
    ↓
Conv1D (1536 channels)
    ↓
Statistical Pooling (mean + std)
    ↓
Linear (192-d embedding)
    ↓
L2 Normalization
```

**关键组件:**

**TDNN Layer:**
```rust
struct TdnnLayer {
    conv: Conv1d,      // 时域卷积
    bn: BatchNorm,     // 批归一化
    dilation: usize,   // 扩张率
}
```

**SE Module (Squeeze-and-Excitation):**
```rust
struct SeModule {
    fc1: Linear,  // 降维
    fc2: Linear,  // 升维
}
// 实现通道注意力机制
```

**扩展点:**
- 加载预训练 ECAPA-TDNN 权重
- 实现其他架构 (x-vectors, ResNet)
- 添加数据增强
- 实现在线学习

### 5. 聚类 (clustering.rs)

**两种算法:**

#### 层次聚类 (Agglomerative)
```rust
while 簇数量 > 目标数量 {
    找到最近的两个簇
    合并它们
    更新距离矩阵
}
```

**Linkage 方法:**
- Single: min(distance(a, b))
- Complete: max(distance(a, b))
- Average: mean(distance(a, b))

#### 谱聚类 (Spectral)
```rust
1. 构建相似度矩阵
2. 计算拉普拉斯矩阵
3. 特征分解
4. K-means 聚类低维嵌入
```

**距离度量:**
- 余弦距离: `1 - cosine_similarity`
- 欧氏距离: `sqrt(sum((a - b)^2))`

**扩展点:**
- 实现自动确定簇数量 (Silhouette, Elbow)
- 添加其他聚类算法 (DBSCAN, HDBSCAN)
- 实现增量聚类
- 添加约束聚类

### 6. Pipeline (pipeline.rs)

**处理流程:**

```rust
fn process(&self, audio: &Audio) -> Result<Vec<DiarizationSegment>> {
    // 1. VAD
    let speech_segments = self.vad.detect(&audio.samples);
    
    // 2. 提取嵌入
    let (embeddings, segments) = self.extract_embeddings(audio, &speech_segments);
    
    // 3. 聚类
    let clusters = self.cluster_speakers(&embeddings);
    
    // 4. 生成输出
    let diarization = self.generate_diarization(&segments, &clusters);
    
    // 5. 后处理
    self.postprocess(diarization)
}
```

**后处理步骤:**
1. 合并相邻的同说话人段
2. 平滑边界
3. 过滤过短的段

**扩展点:**
- 添加 Viterbi 解码
- 实现重排列 (re-segmentation)
- 添加说话人识别 (vs diarization)
- 实现流式处理

## 添加新功能

### 示例 1: 添加新的 VAD 算法

```rust
// 在 vad.rs 中
pub struct MyCustomVad {
    // 你的字段
}

impl MyCustomVad {
    pub fn new() -> Self {
        // 初始化
    }
    
    pub fn detect(&self, audio: &[f32]) -> Vec<SpeechSegment> {
        // 实现检测逻辑
    }
}

// 在 pipeline.rs 中集成
enum VadType {
    Simple(SimpleVad),
    Neural(NeuralVad),
    Custom(MyCustomVad),
}
```

### 示例 2: 添加新的特征类型

```rust
// 在 features.rs 中
pub struct MfccExtractor {
    config: MfccConfig,
}

impl MfccExtractor {
    pub fn compute(&self, signal: &[f32]) -> Vec<Vec<f32>> {
        // 实现 MFCC 提取
    }
}

// 在 embedding.rs 中使用
pub enum FeatureType {
    Mel,
    Mfcc,
    Gfcc,
}
```

### 示例 3: 加载预训练模型

```rust
use candle_nn::VarBuilder;
use hf_hub::api::sync::Api;

pub fn load_pretrained_model(model_id: &str) -> Result<EcapaTdnn> {
    // 1. 从 HuggingFace 下载
    let api = Api::new()?;
    let repo = api.model(model_id.to_string());
    let weights_path = repo.get("model.safetensors")?;
    
    // 2. 加载权重
    let device = Device::cuda_if_available(0)?;
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &[weights_path],
            candle_core::DType::F32,
            &device,
        )?
    };
    
    // 3. 构建模型
    let config = EmbeddingConfig::default();
    let model = EcapaTdnn::new_from_vb(config, vb)?;
    
    Ok(model)
}
```

## 测试

### 单元测试

每个模块都有测试:

```bash
cargo test --lib
```

### 集成测试

```bash
cargo test --test integration_test
```

### 基准测试

```bash
cargo bench
```

### 添加测试

```rust
#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_my_feature() {
        // 准备
        let input = vec![1.0, 2.0, 3.0];
        
        // 执行
        let result = my_function(&input);
        
        // 验证
        assert_eq!(result.len(), 3);
    }
}
```

## 性能优化

### 1. GPU 加速

```rust
let device = Device::cuda_if_available(0)?;
```

### 2. 批处理

```rust
// 批量提取嵌入
let embeddings = embedding_model.extract_batch(&segments)?;
```

### 3. 并行处理

```rust
use rayon::prelude::*;

let results: Vec<_> = files.par_iter()
    .map(|file| process_file(file))
    .collect();
```

### 4. 内存优化

```rust
// 使用内存映射
let audio = unsafe { Mmap::map(&file)? };
```

## 调试技巧

### 1. 可视化中间结果

```rust
// 保存 Mel 特征图
fn save_melspec(features: &[Vec<f32>], path: &str) {
    // 转换为图像并保存
}
```

### 2. 日志输出

```rust
use log::{info, debug, warn};

debug!("Processing segment: {:?}", segment);
info!("Found {} speakers", n_speakers);
warn!("Low confidence: {:.2}", confidence);
```

### 3. 性能分析

```bash
cargo flamegraph --bin speaker-diarization-rust
```

## 代码风格

### Rust 最佳实践

1. **使用 Result 类型处理错误**
```rust
fn process() -> Result<T> {
    let data = load_data()?;
    Ok(process_data(data))
}
```

2. **优先使用借用而非拥有**
```rust
fn process(data: &[f32]) -> Vec<f32> {
    // ...
}
```

3. **使用 Iterator 而非循环**
```rust
let result: Vec<_> = data.iter()
    .filter(|x| x > &0.0)
    .map(|x| x * 2.0)
    .collect();
```

4. **文档注释**
```rust
/// 提取说话人嵌入
///
/// # Arguments
/// * `audio` - 输入音频片段
///
/// # Returns
/// 192 维的嵌入向量
pub fn extract(&self, audio: &[f32]) -> Result<Vec<f32>> {
    // ...
}
```

## 贡献流程

1. Fork 仓库
2. 创建特性分支: `git checkout -b feature/my-feature`
3. 提交更改: `git commit -am 'Add my feature'`
4. 推送分支: `git push origin feature/my-feature`
5. 创建 Pull Request

### PR 检查清单

- [ ] 代码通过 `cargo fmt`
- [ ] 代码通过 `cargo clippy`
- [ ] 所有测试通过 `cargo test`
- [ ] 添加了适当的文档
- [ ] 更新了 CHANGELOG.md

## 常见问题

### Q: 如何调试 Candle 张量?

```rust
println!("Tensor shape: {:?}", tensor.shape());
println!("Tensor values: {:?}", tensor.to_vec1::<f32>()?);
```

### Q: 如何处理 GPU 内存不足?

1. 减少批大小
2. 使用 CPU
3. 分段处理

### Q: 如何提高聚类准确率?

1. 改进嵌入质量
2. 调整聚类参数
3. 使用更好的聚类算法

## 资源

### 论文
- ECAPA-TDNN: https://arxiv.org/abs/2005.07143
- Pyannote: https://arxiv.org/abs/2012.01255

### 工具
- Candle: https://github.com/huggingface/candle
- HuggingFace Hub: https://huggingface.co/

### 社区
- GitHub Discussions
- Discord Server
