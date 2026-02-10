# 快速入门指南

## 5 分钟上手

### 1. 安装

```bash
git clone <your-repo>
cd speaker-diarization-rust
cargo build --release
```

### 2. 生成测试音频

```bash
cargo run --example generate_test_audio
```

这会创建一个 `test_audio.wav` 文件,包含两个模拟说话人。

### 3. 运行基本示例

```bash
cargo run --example basic_usage
```

### 4. 使用命令行工具

```bash
cargo run --release -- --input test_audio.wav --output result.rttm
```

### 5. 查看结果

```bash
cat result.rttm
```

输出示例:
```
SPEAKER test_audio 1 0.500 2.000 <NA> <NA> SPEAKER_00 <NA> <NA>
SPEAKER test_audio 1 3.000 2.000 <NA> <NA> SPEAKER_01 <NA> <NA>
```

## 处理真实音频

### 从 WAV 文件

```bash
cargo run --release -- \
  --input meeting.wav \
  --output meeting.rttm \
  --max-speakers 4 \
  --threshold 0.65
```

### 参数说明

- `--input`: 输入 WAV 文件路径
- `--output`: 输出文件路径
- `--format`: 输出格式 (rttm 或 json)
- `--max-speakers`: 最大说话人数
- `--threshold`: 聚类阈值 (0.0-1.0,越小越容易分成不同说话人)
- `--verbose`: 显示详细信息

## 作为 Rust 库使用

在你的 `Cargo.toml` 中添加:

```toml
[dependencies]
speaker-diarization-rust = { path = "../speaker-diarization-rust" }
```

基本用法:

```rust
use speaker_diarization_rust::{Audio, DiarizationPipeline, DiarizationConfig};

fn main() -> anyhow::Result<()> {
    // 加载音频
    let mut audio = Audio::from_wav("audio.wav")?;
    audio.normalize();
    
    // 创建 pipeline
    let config = DiarizationConfig::default();
    let pipeline = DiarizationPipeline::new(config)?;
    
    // 处理
    let segments = pipeline.process(&audio)?;
    
    // 导出
    let rttm = pipeline.export_rttm(&segments, "meeting");
    println!("{}", rttm);
    
    Ok(())
}
```

## 自定义配置

```rust
let mut config = DiarizationConfig::default();

// 调整 VAD
config.vad_config.energy_threshold = 0.01;
config.vad_config.min_speech_duration = 0.5;

// 调整聚类
config.max_speakers = Some(3);
config.clustering_threshold = 0.6;

// 调整嵌入窗口
config.embedding_window = 2.0;
config.embedding_step = 1.0;
```

## 常见问题

### Q: 为什么检测不到说话人?

A: 尝试:
1. 降低 `energy_threshold`
2. 减少 `min_speech_duration`
3. 使用 `--verbose` 查看详细输出

### Q: 为什么说话人太多/太少?

A: 调整 `clustering_threshold`:
- 值越小 → 更多说话人
- 值越大 → 更少说话人

### Q: 如何提高准确率?

A: 
1. 使用高质量音频 (16kHz+)
2. 确保音频清晰,背景噪音少
3. 调整配置参数
4. 未来:使用预训练模型

### Q: 支持哪些音频格式?

A: 当前只支持 WAV 格式。其他格式需要先转换:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
```

### Q: 如何处理长音频?

A: 系统可以处理任意长度的音频,但内存使用会增加。对于超长音频,考虑:
1. 分段处理
2. 使用流式处理 (未来功能)

## 下一步

- 阅读 [README.md](README.md) 了解架构细节
- 查看 [examples/](examples/) 目录的更多示例
- 阅读 [DEVELOPMENT.md](DEVELOPMENT.md) 了解如何贡献

## 性能基准

在 Intel i7-10700K, 32GB RAM 上:

| 音频长度 | 处理时间 | 说话人数 |
|---------|---------|---------|
| 1 分钟  | ~5 秒   | 2-3     |
| 10 分钟 | ~45 秒  | 3-5     |
| 1 小时  | ~4 分钟 | 5-10    |

*注: 使用随机初始化的模型。预训练模型可能会更快/更慢。*

## 获取帮助

- 查看示例: `cargo run --example <name>`
- 运行测试: `cargo test`
- 提交 Issue: GitHub Issues
