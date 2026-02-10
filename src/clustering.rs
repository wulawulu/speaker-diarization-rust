use anyhow::Result;
use ndarray::{Array1, Array2};
use std::collections::{HashMap, HashSet};

/// 聚类结果
#[derive(Debug, Clone)]
pub struct ClusterResult {
    pub labels: Vec<usize>,
    pub n_clusters: usize,
}

/// 层次聚类
pub struct AgglomerativeClustering {
    n_clusters: Option<usize>,
    distance_threshold: Option<f32>,
    linkage: Linkage,
}

#[derive(Debug, Clone, Copy)]
pub enum Linkage {
    Single,
    Complete,
    Average,
}

impl AgglomerativeClustering {
    pub fn new(n_clusters: Option<usize>, distance_threshold: Option<f32>) -> Self {
        AgglomerativeClustering {
            n_clusters,
            distance_threshold,
            linkage: Linkage::Average,
        }
    }
    
    pub fn with_linkage(mut self, linkage: Linkage) -> Self {
        self.linkage = linkage;
        self
    }
    
    /// 拟合聚类
    pub fn fit(&self, embeddings: &[Vec<f32>]) -> Result<ClusterResult> {
        let n_samples = embeddings.len();
        
        if n_samples == 0 {
            anyhow::bail!("No embeddings provided");
        }
        
        // 计算距离矩阵
        let distances = self.compute_distance_matrix(embeddings);
        
        // 初始化:每个样本是一个簇
        let mut clusters: Vec<HashSet<usize>> = (0..n_samples)
            .map(|i| {
                let mut set = HashSet::new();
                set.insert(i);
                set
            })
            .collect();
        
        let mut cluster_distances = distances.clone();
        
        // 层次聚类
        while clusters.len() > 1 {
            // 找到最近的两个簇
            let (i, j, min_dist) = self.find_closest_clusters(&clusters, &cluster_distances);
            
            // 检查是否达到停止条件
            if let Some(threshold) = self.distance_threshold {
                if min_dist > threshold {
                    break;
                }
            }
            
            if let Some(n) = self.n_clusters {
                if clusters.len() <= n {
                    break;
                }
            }
            
            // 合并簇
            let mut new_cluster = clusters[i].clone();
            new_cluster.extend(&clusters[j]);
            
            // 更新距离矩阵
            self.update_distances(&mut cluster_distances, &clusters, i, j, &new_cluster);
            
            // 删除旧簇,添加新簇
            let max_idx = i.max(j);
            let min_idx = i.min(j);
            
            clusters.remove(max_idx);
            clusters.remove(min_idx);
            clusters.push(new_cluster);
        }
        
        // 生成标签
        let mut labels = vec![0; n_samples];
        for (cluster_id, cluster) in clusters.iter().enumerate() {
            for &sample_id in cluster {
                labels[sample_id] = cluster_id;
            }
        }
        
        Ok(ClusterResult {
            labels,
            n_clusters: clusters.len(),
        })
    }
    
    fn compute_distance_matrix(&self, embeddings: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = embeddings.len();
        let mut distances = vec![vec![0.0; n]; n];
        
        for i in 0..n {
            for j in (i + 1)..n {
                let dist = self.cosine_distance(&embeddings[i], &embeddings[j]);
                distances[i][j] = dist;
                distances[j][i] = dist;
            }
        }
        
        distances
    }
    
    fn cosine_distance(&self, a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        
        if norm_a > 0.0 && norm_b > 0.0 {
            1.0 - dot / (norm_a * norm_b)
        } else {
            1.0
        }
    }
    
    fn find_closest_clusters(
        &self,
        clusters: &[HashSet<usize>],
        distances: &[Vec<f32>],
    ) -> (usize, usize, f32) {
        let mut min_dist = f32::MAX;
        let mut min_i = 0;
        let mut min_j = 1;
        
        for i in 0..clusters.len() {
            for j in (i + 1)..clusters.len() {
                let dist = self.cluster_distance(&clusters[i], &clusters[j], distances);
                if dist < min_dist {
                    min_dist = dist;
                    min_i = i;
                    min_j = j;
                }
            }
        }
        
        (min_i, min_j, min_dist)
    }
    
    fn cluster_distance(
        &self,
        cluster1: &HashSet<usize>,
        cluster2: &HashSet<usize>,
        distances: &[Vec<f32>],
    ) -> f32 {
        match self.linkage {
            Linkage::Single => {
                // 最小距离
                let mut min_dist = f32::MAX;
                for &i in cluster1 {
                    for &j in cluster2 {
                        min_dist = min_dist.min(distances[i][j]);
                    }
                }
                min_dist
            }
            Linkage::Complete => {
                // 最大距离
                let mut max_dist = 0.0;
                for &i in cluster1 {
                    for &j in cluster2 {
                        max_dist = f32::max(max_dist, distances[i][j]);
                    }
                }
                max_dist
            }
            Linkage::Average => {
                // 平均距离
                let mut sum = 0.0;
                let mut count = 0;
                for &i in cluster1 {
                    for &j in cluster2 {
                        sum += distances[i][j];
                        count += 1;
                    }
                }
                if count > 0 {
                    sum / count as f32
                } else {
                    0.0
                }
            }
        }
    }
    
    fn update_distances(
        &self,
        distances: &mut Vec<Vec<f32>>,
        clusters: &[HashSet<usize>],
        i: usize,
        j: usize,
        new_cluster: &HashSet<usize>,
    ) {
        // 这个简化版本不更新距离矩阵,而是在需要时重新计算
        // 完整实现应该更新距离以提高效率
    }
}

/// 谱聚类
pub struct SpectralClustering {
    n_clusters: usize,
    sigma: f32,
}

impl SpectralClustering {
    pub fn new(n_clusters: usize) -> Self {
        SpectralClustering {
            n_clusters,
            sigma: 1.0,
        }
    }
    
    pub fn fit(&self, embeddings: &[Vec<f32>]) -> Result<ClusterResult> {
        let n = embeddings.len();
        
        if n < self.n_clusters {
            anyhow::bail!("Number of samples less than number of clusters");
        }
        
        // 构建相似度矩阵
        let similarity = self.build_similarity_matrix(embeddings);
        
        // 构建度矩阵
        let degree = self.compute_degree_matrix(&similarity);
        
        // 计算归一化拉普拉斯矩阵
        let laplacian = self.normalized_laplacian(&similarity, &degree);
        
        // 特征分解 (这里用简化版本,实际应该使用专门的特征分解库)
        let eigenvectors = self.compute_eigenvectors(&laplacian, self.n_clusters);
        
        // K-means 聚类
        let labels = self.kmeans_clustering(&eigenvectors, self.n_clusters);
        
        Ok(ClusterResult {
            labels,
            n_clusters: self.n_clusters,
        })
    }
    
    fn build_similarity_matrix(&self, embeddings: &[Vec<f32>]) -> Array2<f32> {
        let n = embeddings.len();
        let mut similarity = Array2::zeros((n, n));
        
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let dist = self.euclidean_distance(&embeddings[i], &embeddings[j]);
                    similarity[[i, j]] = (-dist * dist / (2.0 * self.sigma * self.sigma)).exp();
                }
            }
        }
        
        similarity
    }
    
    fn euclidean_distance(&self, a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt()
    }
    
    fn compute_degree_matrix(&self, similarity: &Array2<f32>) -> Array1<f32> {
        similarity.sum_axis(ndarray::Axis(1))
    }
    
    fn normalized_laplacian(&self, similarity: &Array2<f32>, degree: &Array1<f32>) -> Array2<f32> {
        let n = similarity.shape()[0];
        let mut laplacian = Array2::zeros((n, n));
        
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    laplacian[[i, j]] = 1.0;
                } else if degree[i] > 0.0 && degree[j] > 0.0 {
                    laplacian[[i, j]] = -similarity[[i, j]] / (degree[i] * degree[j]).sqrt();
                }
            }
        }
        
        laplacian
    }
    
    fn compute_eigenvectors(&self, _matrix: &Array2<f32>, k: usize) -> Vec<Vec<f32>> {
        // 简化版本:返回随机向量
        // 实际实现应该使用适当的特征分解算法
        let n = _matrix.shape()[0];
        vec![vec![0.0; k]; n]
    }
    
    fn kmeans_clustering(&self, data: &[Vec<f32>], k: usize) -> Vec<usize> {
        let n = data.len();
        
        if n == 0 {
            return Vec::new();
        }
        
        // 简单的 K-means 实现
        let dim = data[0].len();
        
        // 初始化中心点
        let mut centroids: Vec<Vec<f32>> = (0..k)
            .map(|i| data[i * n / k].clone())
            .collect();
        
        let mut labels = vec![0; n];
        let max_iter = 100;
        
        for _ in 0..max_iter {
            // 分配标签
            for (i, point) in data.iter().enumerate() {
                let mut min_dist = f32::MAX;
                let mut best_cluster = 0;
                
                for (j, centroid) in centroids.iter().enumerate() {
                    let dist = self.euclidean_distance(point, centroid);
                    if dist < min_dist {
                        min_dist = dist;
                        best_cluster = j;
                    }
                }
                
                labels[i] = best_cluster;
            }
            
            // 更新中心点
            let mut new_centroids = vec![vec![0.0; dim]; k];
            let mut counts = vec![0; k];
            
            for (i, point) in data.iter().enumerate() {
                let cluster = labels[i];
                for (j, &val) in point.iter().enumerate() {
                    new_centroids[cluster][j] += val;
                }
                counts[cluster] += 1;
            }
            
            for (i, count) in counts.iter().enumerate() {
                if *count > 0 {
                    for j in 0..dim {
                        new_centroids[i][j] /= *count as f32;
                    }
                }
            }
            
            centroids = new_centroids;
        }
        
        labels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_agglomerative_clustering() {
        // 创建测试数据:两个明显的簇
        let embeddings = vec![
            vec![1.0, 0.0],
            vec![1.1, 0.1],
            vec![0.0, 1.0],
            vec![0.1, 1.1],
        ];
        
        let clustering = AgglomerativeClustering::new(Some(2), None);
        let result = clustering.fit(&embeddings).unwrap();
        
        assert_eq!(result.n_clusters, 2);
        
        // 检查簇的分配是否合理
        assert_eq!(result.labels[0], result.labels[1]);
        assert_eq!(result.labels[2], result.labels[3]);
        assert_ne!(result.labels[0], result.labels[2]);
    }
}
