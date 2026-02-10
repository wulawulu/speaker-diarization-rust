# 🚀 立即开始使用

## 第一步:构建项目

```bash
cd speaker-diarization-rust
cargo build --release
```

## 第二步:生成测试音频

```bash
cargo run --example generate_test_audio
```

这会创建 `test_audio.wav`(约 10 秒,包含两个模拟说话人)

## 第三步:运行基本示例

```bash
cargo run --example basic_usage
```

你会看到完整的处理流程和结果!

## 第四步:使用命令行工具

```bash
# 基本使用
cargo run --release -- --input test_audio.wav --output result.rttm

# 查看帮助
cargo run --release -- --help

# 自定义参数
cargo run --release -- \
  --input test_audio.wav \
  --output result.json \
  --format json \
  --max-speakers 3 \
  --threshold 0.6 \
  --verbose
```

## 查看结果

```bash
# RTTM 格式
cat result.rttm

# JSON 格式
cat result.json | jq .
```

## 作为库使用

在你的 `Cargo.toml`:

```toml
[dependencies]
speaker-diarization-rust = { path = "../speaker-diarization-rust" }
anyhow = "1.0"
```

在你的代码中:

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

## 下一步

- 📖 阅读 [README.md](README.md) 了解详细信息
- 🚀 查看 [QUICKSTART.md](QUICKSTART.md) 完整指南
- 💻 阅读 [DEVELOPMENT.md](DEVELOPMENT.md) 开发文档
- 🗺️ 查看 [ROADMAP.md](ROADMAP.md) 了解未来计划

## 文件结构

```
speaker-diarization-rust/
├── Cargo.toml              # 项目配置
├── README.md               # 项目说明
├── QUICKSTART.md           # 快速入门
├── DEVELOPMENT.md          # 开发指南
├── ROADMAP.md              # 路线图
├── PROJECT_OVERVIEW.md     # 项目概览
├── src/
│   ├── main.rs            # CLI 工具
│   ├── lib.rs             # 库接口
│   ├── audio.rs           # 音频处理
│   ├── features.rs        # 特征提取
│   ├── vad.rs             # 语音检测
│   ├── embedding.rs       # 说话人嵌入
│   ├── clustering.rs      # 聚类算法
│   └── pipeline.rs        # 完整流程
└── examples/
    ├── generate_test_audio.rs  # 生成测试音频
    ├── basic_usage.rs          # 基本示例
    └── advanced_usage.rs       # 高级示例
```

## 常用命令

```bash
# 构建
cargo build --release

# 运行测试
cargo test

# 运行示例
cargo run --example <example_name>

# 格式化代码
cargo fmt

# 检查代码
cargo clippy

# 生成文档
cargo doc --open
```

## 需要帮助?

- 查看文档
- 运行示例
- 阅读代码注释
- 提交 Issue

开始享受 speaker diarization 吧! 🎉
