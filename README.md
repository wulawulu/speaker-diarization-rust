# Speaker Diarization in Rust

这是一个用 Rust 和 Candle 实现的说话人分离(Speaker Diarization)系统,灵感来自 pyannote/speaker-diarization。

## 功能特性

- **语音活动检测 (VAD)**: 基于能量和频谱特征的语音检测
- **说话人嵌入提取**: 简化的 ECAPA-TDNN 架构
- **说话人聚类**: 层次聚类和谱聚类
- **完整的处理 Pipeline**: 从音频到最终的说话人标注

## 架构

```
音频输入 → VAD → 嵌入提取 → 聚类 → 后处理 → 输出
```

### 核心组件

1. **audio.rs**: 音频加载、重采样、归一化
2. **features.rs**: Mel-spectrogram 特征提取
3. **vad.rs**: 语音活动检测 (能量 + 频谱)
4. **embedding.rs**: 说话人嵌入提取 (ECAPA-TDNN)
5. **clustering.rs**: 层次聚类和谱聚类
6. **pipeline.rs**: 完整的 diarization pipeline

## 安装

```bash
cargo build --release
```

## 使用方法

### 命令行

```bash
# 基本使用
cargo run --release -- --input audio.wav --output result.rttm

# 指定说话人数量
cargo run --release -- \
  --input audio.wav \
  --output result.rttm \
  --max-speakers 3

# JSON 格式输出
cargo run --release -- \
  --input audio.wav \
  --output result.json \
  --format json

# 调整聚类阈值
cargo run --release -- \
  --input audio.wav \
  --threshold 0.5 \
  --verbose
```

### 作为库使用

```rust
use speaker_diarization_rust::{Audio, DiarizationPipeline, DiarizationConfig};

fn main() -> anyhow::Result<()> {
    // 加载音频
    let mut audio = Audio::from_wav("audio.wav")?;
    audio.normalize();
    
    // 创建配置
    let config = DiarizationConfig::default();
    
    // 创建 pipeline
    let pipeline = DiarizationPipeline::new(config)?;
    
    // 处理
    let segments = pipeline.process(&audio)?;
    
    // 导出结果
    let rttm = pipeline.export_rttm(&segments, "meeting");
    println!("{}", rttm);
    
    Ok(())
}
```

## 配置选项

### DiarizationConfig

```rust
DiarizationConfig {
    vad_config: VadConfig {
        energy_threshold: 0.02,
        min_speech_duration: 0.3,  // 秒
        min_silence_duration: 0.3, // 秒
        window_size: 0.025,        // 秒
        frame_shift: 0.010,        // 秒
    },
    embedding_config: EmbeddingConfig {
        embedding_dim: 192,
        segment_length: 3.0,       // 秒
    },
    min_speakers: Some(1),
    max_speakers: None,
    embedding_window: 1.5,         // 秒
    embedding_step: 0.75,          // 秒
    clustering_threshold: 0.7,
}
```

## 输出格式

### RTTM (Rich Transcription Time Marked)

```
SPEAKER meeting 1 0.500 2.300 <NA> <NA> SPEAKER_00 <NA> <NA>
SPEAKER meeting 1 3.100 1.800 <NA> <NA> SPEAKER_01 <NA> <NA>
SPEAKER meeting 1 5.200 3.500 <NA> <NA> SPEAKER_00 <NA> <NA>
```

### JSON

```json
[
  {
    "start": 0.5,
    "end": 2.8,
    "speaker": "SPEAKER_00",
    "confidence": 0.95
  },
  {
    "start": 3.1,
    "end": 4.9,
    "speaker": "SPEAKER_01",
    "confidence": 0.92
  }
]
```

## 技术细节

### VAD 算法

当前实现使用简单但有效的基于能量和频谱的方法:

1. 计算每帧的能量
2. 计算 Mel-spectrogram
3. 结合能量和频谱特征计算语音概率
4. 平滑概率序列
5. 检测和合并语音段

### 嵌入提取

简化的 ECAPA-TDNN 架构:

- TDNN 层用于时序建模
- SE (Squeeze-and-Excitation) 模块用于通道注意力
- 统计池化 (mean + std)
- L2 归一化的嵌入向量

### 聚类

支持两种聚类方法:

1. **层次聚类** (Agglomerative)
   - Single/Complete/Average linkage
   - 可指定簇数量或距离阈值
   
2. **谱聚类** (Spectral)
   - 基于相似度矩阵
   - 适合非凸簇

## 限制和改进方向

当前这是一个简化的实现版本,以下是主要限制和改进方向:

### 限制

1. **模型权重**: 使用随机初始化,没有加载预训练权重
2. **VAD 精度**: 基于能量的 VAD 不如深度学习模型
3. **嵌入质量**: 简化的网络架构,性能不如完整的 ECAPA-TDNN
4. **重叠语音**: 不处理多人同时说话的情况

### 改进方向

1. **加载预训练模型**
   ```rust
   // 从 HuggingFace 加载权重
   let model_id = "pyannote/segmentation";
   let api = hf_hub::api::sync::Api::new()?;
   let weights = api.model(model_id.to_string())
       .get("pytorch_model.bin")?;
   ```

2. **改进 VAD**
   - 使用 pyannote 的分割模型
   - 支持重叠语音检测

3. **改进嵌入**
   - 完整的 ECAPA-TDNN 实现
   - 支持更多预训练模型

4. **重排列 (Re-segmentation)**
   - Viterbi 解码
   - 基于嵌入的精细化边界调整

5. **性能优化**
   - GPU 加速
   - 批处理推理
   - 并行处理

## 从预训练模型加载

要使用预训练模型,你需要:

1. 下载 pyannote 模型并转换为 safetensors
2. 修改模型加载代码:

```rust
use candle_nn::VarBuilder;

// 从 safetensors 加载
let weights_path = "models/segmentation.safetensors";
let device = Device::cuda_if_available(0)?;
let vb = unsafe {
    VarBuilder::from_mmaped_safetensors(
        &[weights_path],
        candle_core::DType::F32,
        &device,
    )?
};

// 构建模型
let model = VadModel::new(vb)?;
```

## 测试

```bash
# 运行所有测试
cargo test

# 运行特定测试
cargo test test_vad
cargo test test_clustering

# 显示输出
cargo test -- --nocapture
```

## 性能基准

在标准测试集上的性能 (需要预训练模型):

| 指标 | 值 |
|------|-----|
| DER (Diarization Error Rate) | TBD |
| 处理速度 | TBD |
| 内存使用 | TBD |

## 依赖

- **candle-core**: 深度学习框架
- **hound**: WAV 文件处理
- **rubato**: 音频重采样
- **realfft**: FFT 计算
- **ndarray**: 数值计算
- **linfa**: 机器学习算法

## 许可证

MIT

## 贡献

欢迎 PR 和 Issue!

## 参考

- [pyannote.audio](https://github.com/pyannote/pyannote-audio)
- [ECAPA-TDNN](https://arxiv.org/abs/2005.07143)
- [Candle](https://github.com/huggingface/candle)

## 作者

Speaker Diarization Rust Implementation
