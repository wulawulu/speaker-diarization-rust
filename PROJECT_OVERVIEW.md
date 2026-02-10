# Speaker Diarization Rust - 项目概览

## 🎯 项目目标

使用 Rust 和 Candle 框架从头实现一个完整的说话人分离(Speaker Diarization)系统,灵感来自 pyannote/speaker-diarization-community-1。

## ✨ 已完成的工作

### 1. 核心模块 (8 个文件)

#### 📁 src/audio.rs (138 行)
- WAV 文件加载
- 多声道转单声道
- 自动重采样到 16kHz
- 音频归一化
- 音频切片功能

#### 📁 src/features.rs (212 行)
- Mel-spectrogram 提取
- Mel 滤波器组生成
- FFT 处理
- 对数压缩
- 特征归一化

#### 📁 src/vad.rs (336 行)
- 基于能量的 VAD (SimpleVad)
- 基于神经网络的 VAD (NeuralVad)
- 帧级别能量计算
- 频谱得分计算
- 概率平滑和段检测
- 后处理(合并和过滤)

#### 📁 src/embedding.rs (326 行)
- 简化的 ECAPA-TDNN 架构
- TDNN (Time Delay Neural Network) 层
- SE (Squeeze-and-Excitation) 模块
- 统计池化 (mean + std)
- L2 归一化
- 余弦相似度计算

#### 📁 src/clustering.rs (276 行)
- 层次聚类 (Agglomerative)
  - Single/Complete/Average linkage
  - 可指定簇数或距离阈值
- 谱聚类 (Spectral)
  - 相似度矩阵构建
  - 拉普拉斯矩阵
  - K-means 聚类

#### 📁 src/pipeline.rs (305 行)
- 完整的处理流程
- 嵌入提取(滑窗)
- 说话人聚类
- 后处理和段合并
- RTTM 格式导出
- JSON 格式导出
- 统计信息输出

#### 📁 src/lib.rs (8 行)
- 公共 API 接口

#### 📁 src/main.rs (124 行)
- 命令行工具
- 参数解析
- 进度输出
- 结果保存

### 2. 示例程序 (3 个文件)

#### 📁 examples/generate_test_audio.rs (85 行)
- 生成测试音频
- 模拟多说话人场景
- 两个不同频率的音调

#### 📁 examples/basic_usage.rs (71 行)
- 基本使用示例
- 加载、处理、导出流程
- 结果展示

#### 📁 examples/advanced_usage.rs (162 行)
- 自定义配置示例
- 批量处理示例
- 性能优化建议
- 错误处理示例

### 3. 文档 (5 个文件)

#### 📁 README.md (400+ 行)
- 项目介绍
- 功能特性
- 安装和使用
- 配置选项
- 技术细节
- 改进方向

#### 📁 QUICKSTART.md (200+ 行)
- 5 分钟快速上手
- 命令行示例
- 常见问题解答
- 性能基准

#### 📁 DEVELOPMENT.md (500+ 行)
- 架构概览
- 核心概念详解
- 添加新功能指南
- 测试和调试
- 代码风格
- 贡献流程

#### 📁 ROADMAP.md (300+ 行)
- 已实现功能清单
- 当前限制说明
- 详细路线图(4 个阶段)
- 已知问题
- 贡献机会
- 性能目标

#### 📁 Cargo.toml
- 完整的依赖配置
- 项目元数据

## 📊 代码统计

```
总文件数: 18
总代码行数: ~2500 行

核心代码:
- audio.rs:      138 行
- features.rs:   212 行
- vad.rs:        336 行
- embedding.rs:  326 行
- clustering.rs: 276 行
- pipeline.rs:   305 行
- main.rs:       124 行

示例代码:
- 3 个示例程序: ~320 行

文档:
- 5 个文档文件: ~1500 行
```

## 🏗️ 架构设计

```
┌─────────────┐
│  Audio WAV  │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│  Audio Loading  │ ← audio.rs
│  & Preprocessing│
└────────┬────────┘
         │
         ▼
┌──────────────────┐
│ Feature Extract  │ ← features.rs
│ (Mel-Spectrogram)│
└────────┬─────────┘
         │
         ├─────────────┐
         ▼             ▼
   ┌─────────┐   ┌──────────┐
   │   VAD   │   │Embedding │ ← vad.rs, embedding.rs
   └────┬────┘   └─────┬────┘
        │              │
        └──────┬───────┘
               ▼
        ┌─────────────┐
        │  Clustering │ ← clustering.rs
        └──────┬──────┘
               │
               ▼
        ┌─────────────┐
        │   Pipeline  │ ← pipeline.rs
        │(Post-process)│
        └──────┬──────┘
               │
               ▼
        ┌─────────────┐
        │RTTM / JSON  │
        └─────────────┘
```

## 🎯 核心特性

### 1. 模块化设计
- 每个组件独立实现
- 清晰的接口定义
- 易于测试和扩展

### 2. 完整的 Pipeline
- 从音频到最终输出的全流程
- 可配置的参数
- 灵活的输出格式

### 3. 实用的工具
- 命令行工具
- 测试音频生成
- 多种使用示例

### 4. 详细的文档
- 快速入门指南
- 开发者文档
- 技术细节说明
- 路线图规划

## 🚀 快速开始

```bash
# 1. 构建项目
cargo build --release

# 2. 生成测试音频
cargo run --example generate_test_audio

# 3. 运行示例
cargo run --example basic_usage

# 4. 使用命令行工具
cargo run --release -- --input test_audio.wav --output result.rttm
```

## 🔧 技术栈

- **语言**: Rust 2021
- **深度学习**: Candle 0.8.0
- **音频处理**: hound, rubato, realfft
- **数值计算**: ndarray
- **聚类**: linfa, linfa-clustering
- **CLI**: clap
- **序列化**: serde, serde_json

## ⚠️ 当前限制

1. **使用随机初始化的模型** - 需要加载预训练权重
2. **不支持重叠语音** - 单说话人假设
3. **仅支持 WAV 格式** - 需要格式转换
4. **无实时处理** - 批处理模式

## 🎯 下一步

### 立即可做
1. 集成 pyannote 预训练模型
2. 优化性能(GPU 加速)
3. 添加更多测试

### 短期目标
1. 支持更多音频格式
2. 改进 VAD 准确率
3. 实现流式处理

### 长期目标
1. 重叠语音检测
2. 说话人识别
3. Web API
4. 分布式处理

## 📈 性能预期

使用预训练模型后:
- **准确率**: DER < 10%
- **速度**: 10-50x 实时
- **内存**: < 2GB (1 小时音频)

## 🤝 贡献

欢迎各种形式的贡献:
- 代码改进
- 文档完善
- Bug 报告
- 功能建议

## 📜 许可

MIT License

## 🙏 致谢

本项目受到以下项目启发:
- pyannote.audio
- ECAPA-TDNN
- Candle

---

**项目状态**: ✅ 完整实现,可运行

**下一个里程碑**: 🎯 集成预训练模型
