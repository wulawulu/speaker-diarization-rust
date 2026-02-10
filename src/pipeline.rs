use crate::audio::Audio;
use crate::clustering::{AgglomerativeClustering, ClusterResult};
use crate::embedding::{EmbeddingConfig, SpeakerEmbedding};
use crate::vad::{SimpleVad, SpeechSegment, VadConfig};
use anyhow::Result;
use std::collections::HashMap;

/// Diarization 结果中的一个段
#[derive(Debug, Clone)]
pub struct DiarizationSegment {
    pub start: f32,
    pub end: f32,
    pub speaker: String,
    pub confidence: f32,
}

/// Diarization 配置
#[derive(Debug, Clone)]
pub struct DiarizationConfig {
    pub vad_config: VadConfig,
    pub embedding_config: EmbeddingConfig,
    pub min_speakers: Option<usize>,
    pub max_speakers: Option<usize>,
    pub embedding_window: f32,      // 秒
    pub embedding_step: f32,         // 秒
    pub clustering_threshold: f32,
}

impl Default for DiarizationConfig {
    fn default() -> Self {
        DiarizationConfig {
            vad_config: VadConfig::default(),
            embedding_config: EmbeddingConfig::default(),
            min_speakers: Some(1),
            max_speakers: None,
            embedding_window: 1.5,
            embedding_step: 0.75,
            clustering_threshold: 0.7,
        }
    }
}

/// 说话人分离 Pipeline
pub struct DiarizationPipeline {
    config: DiarizationConfig,
    vad: SimpleVad,
    embedding_model: SpeakerEmbedding,
}

impl DiarizationPipeline {
    pub fn new(config: DiarizationConfig) -> Result<Self> {
        let vad = SimpleVad::new(config.vad_config.clone());
        let embedding_model = SpeakerEmbedding::new(config.embedding_config.clone())?;
        
        Ok(DiarizationPipeline {
            config,
            vad,
            embedding_model,
        })
    }
    
    /// 处理音频文件
    pub fn process(&self, audio: &Audio) -> Result<Vec<DiarizationSegment>> {
        println!("Step 1: Voice Activity Detection...");
        let speech_segments = self.vad.detect(&audio.samples);
        println!("  Found {} speech segments", speech_segments.len());
        
        if speech_segments.is_empty() {
            return Ok(Vec::new());
        }
        
        println!("Step 2: Extract speaker embeddings...");
        let (embeddings, embedding_segments) = self.extract_embeddings(audio, &speech_segments)?;
        println!("  Extracted {} embeddings", embeddings.len());
        
        if embeddings.is_empty() {
            return Ok(Vec::new());
        }
        
        println!("Step 3: Clustering speakers...");
        let cluster_result = self.cluster_speakers(&embeddings)?;
        println!("  Identified {} speakers", cluster_result.n_clusters);
        
        println!("Step 4: Generate diarization output...");
        let diarization = self.generate_diarization(
            &embedding_segments,
            &cluster_result,
        );
        
        println!("Step 5: Post-processing...");
        let final_diarization = self.postprocess(diarization);
        
        Ok(final_diarization)
    }
    
    /// 提取说话人嵌入
    fn extract_embeddings(
        &self,
        audio: &Audio,
        speech_segments: &[SpeechSegment],
    ) -> Result<(Vec<Vec<f32>>, Vec<EmbeddingSegment>)> {
        let mut embeddings = Vec::new();
        let mut segments = Vec::new();
        
        let window_samples = (self.config.embedding_window * audio.sample_rate as f32) as usize;
        let step_samples = (self.config.embedding_step * audio.sample_rate as f32) as usize;
        
        for speech_seg in speech_segments {
            let start_sample = (speech_seg.start * audio.sample_rate as f32) as usize;
            let end_sample = (speech_seg.end * audio.sample_rate as f32) as usize;
            
            // 滑窗提取嵌入
            let mut current_pos = start_sample;
            while current_pos + window_samples <= end_sample {
                let window_end = current_pos + window_samples;
                let audio_window = &audio.samples[current_pos..window_end];
                
                // 提取嵌入
                let embedding = self.embedding_model.extract(audio_window)?;
                
                let segment = EmbeddingSegment {
                    start: current_pos as f32 / audio.sample_rate as f32,
                    end: window_end as f32 / audio.sample_rate as f32,
                    embedding_idx: embeddings.len(),
                };
                
                embeddings.push(embedding);
                segments.push(segment);
                
                current_pos += step_samples;
            }
        }
        
        Ok((embeddings, segments))
    }
    
    /// 聚类说话人
    fn cluster_speakers(&self, embeddings: &[Vec<f32>]) -> Result<ClusterResult> {
        // 确定簇数量
        let n_clusters = if let Some(max_speakers) = self.config.max_speakers {
            // 使用距离阈值聚类
            let clustering = AgglomerativeClustering::new(
                None,
                Some(self.config.clustering_threshold),
            );
            let result = clustering.fit(embeddings)?;
            
            // 限制最大说话人数
            if result.n_clusters > max_speakers {
                let clustering = AgglomerativeClustering::new(Some(max_speakers), None);
                clustering.fit(embeddings)?
            } else {
                result
            }
        } else {
            // 自动确定簇数量
            let clustering = AgglomerativeClustering::new(
                None,
                Some(self.config.clustering_threshold),
            );
            clustering.fit(embeddings)?
        };
        
        Ok(n_clusters)
    }
    
    /// 生成 diarization 输出
    fn generate_diarization(
        &self,
        embedding_segments: &[EmbeddingSegment],
        cluster_result: &ClusterResult,
    ) -> Vec<DiarizationSegment> {
        let mut segments = Vec::new();
        
        for seg in embedding_segments {
            let speaker_id = cluster_result.labels[seg.embedding_idx];
            let speaker_label = format!("SPEAKER_{:02}", speaker_id);
            
            segments.push(DiarizationSegment {
                start: seg.start,
                end: seg.end,
                speaker: speaker_label,
                confidence: 1.0,
            });
        }
        
        segments
    }
    
    /// 后处理:合并相邻的同说话人段
    fn postprocess(&self, mut segments: Vec<DiarizationSegment>) -> Vec<DiarizationSegment> {
        if segments.is_empty() {
            return segments;
        }
        
        // 按时间排序
        segments.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
        
        // 合并相邻段
        let mut merged = Vec::new();
        let mut current = segments[0].clone();
        
        for segment in segments.iter().skip(1) {
            if segment.speaker == current.speaker && segment.start - current.end < 0.5 {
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
    
    /// 导出为 RTTM 格式
    pub fn export_rttm(&self, segments: &[DiarizationSegment], file_id: &str) -> String {
        let mut rttm = String::new();
        
        for segment in segments {
            let duration = segment.end - segment.start;
            rttm.push_str(&format!(
                "SPEAKER {} 1 {:.3} {:.3} <NA> <NA> {} <NA> <NA>
",
                file_id,
                segment.start,
                duration,
                segment.speaker
            ));
        }
        
        rttm
    }
    
    /// 导出为 JSON
    pub fn export_json(&self, segments: &[DiarizationSegment]) -> Result<String> {
        #[derive(serde::Serialize)]
        struct JsonSegment {
            start: f32,
            end: f32,
            speaker: String,
            confidence: f32,
        }
        
        let json_segments: Vec<JsonSegment> = segments
            .iter()
            .map(|seg| JsonSegment {
                start: seg.start,
                end: seg.end,
                speaker: seg.speaker.clone(),
                confidence: seg.confidence,
            })
            .collect();
        
        Ok(serde_json::to_string_pretty(&json_segments)?)
    }
    
    /// 打印统计信息
    pub fn print_statistics(&self, segments: &[DiarizationSegment]) {
        let mut speaker_durations: HashMap<String, f32> = HashMap::new();
        
        for segment in segments {
            let duration = segment.end - segment.start;
            *speaker_durations.entry(segment.speaker.clone()).or_insert(0.0) += duration;
        }
        
        println!("
Speaker Statistics:");
        println!("{:-<50}", "");
        
        let mut speakers: Vec<_> = speaker_durations.iter().collect();
        speakers.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
        
        for (speaker, duration) in speakers {
            let percentage = duration / segments.iter()
                .map(|s| s.end - s.start)
                .sum::<f32>() * 100.0;
            
            println!("{}: {:.2}s ({:.1}%)", speaker, duration, percentage);
        }
    }
}

#[derive(Debug, Clone)]
struct EmbeddingSegment {
    start: f32,
    end: f32,
    embedding_idx: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_pipeline() {
        // 创建测试配置
        let config = DiarizationConfig::default();
        let pipeline = DiarizationPipeline::new(config).unwrap();
        
        // 创建测试音频
        let audio = Audio {
            samples: vec![0.1; 48000], // 3秒
            sample_rate: 16000,
            duration_seconds: 3.0,
        };
        
        // 处理
        let result = pipeline.process(&audio);
        
        assert!(result.is_ok());
    }
}
