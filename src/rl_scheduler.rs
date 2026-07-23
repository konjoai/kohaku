use crate::hypervector::Result;
use crate::hypervector::KohakuError;
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy)]
pub struct Episode {
    pub episode_id: u64,
    pub total_recall: f32,
    pub latency_ms: f32,
    pub decay_schedule: f32,
    pub memory_used_mb: f32,
    pub reward: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct PolicyUpdate {
    pub old_schedule: f32,
    pub new_schedule: f32,
    pub improvement: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct ConvergenceStats {
    pub converged: bool,
    pub convergence_episode: u64,
    pub best_reward: f32,
    pub stability_window: u32,
    pub episodes_to_convergence: u64,
}

pub struct RLScheduler {
    current_schedule: f32,
    min_schedule: f32,
    max_schedule: f32,
    learning_rate: f32,
    episode_buffer: VecDeque<Episode>,
    max_buffer_size: usize,
    episode_counter: u64,
    total_reward: f32,
    best_reward: f32,
    best_schedule: f32,
    convergence_threshold: f32,
    stability_window: u32,
}

impl RLScheduler {
    pub fn new(
        initial_schedule: f32,
        learning_rate: f32,
        convergence_threshold: f32,
    ) -> Result<Self> {
        if !(0.0..=1.0).contains(&initial_schedule) || initial_schedule.is_nan() {
            return Err(KohakuError::InvalidDimensions(
                format!("Initial schedule must be in [0, 1], got {}", initial_schedule),
            ));
        }

        if learning_rate.is_nan() || learning_rate <= 0.0 {
            return Err(KohakuError::InvalidDimensions(
                format!("Learning rate must be positive, got {}", learning_rate),
            ));
        }

        if !(0.0..=1.0).contains(&convergence_threshold) || convergence_threshold.is_nan() {
            return Err(KohakuError::InvalidDimensions(
                format!("Convergence threshold must be in [0, 1], got {}", convergence_threshold),
            ));
        }

        Ok(RLScheduler {
            current_schedule: initial_schedule,
            min_schedule: 0.01,
            max_schedule: 0.99,
            learning_rate,
            episode_buffer: VecDeque::new(),
            max_buffer_size: 100,
            episode_counter: 0,
            total_reward: 0.0,
            best_reward: -1.0,
            best_schedule: initial_schedule,
            convergence_threshold,
            stability_window: 20,
        })
    }

    pub fn compute_reward(&self, recall: f32, latency_ms: f32, memory_mb: f32) -> Result<f32> {
        if !recall.is_finite() || !latency_ms.is_finite() || !memory_mb.is_finite() {
            return Err(KohakuError::InvalidDimensions(
                "Non-finite values in reward computation".to_string(),
            ));
        }

        let normalized_recall = recall.max(0.0).min(1.0);
        let normalized_latency = 1.0 - (latency_ms / 1000.0).min(1.0);
        let normalized_memory = 1.0 - (memory_mb / 1024.0).min(1.0);

        let reward = 0.5 * normalized_recall + 0.3 * normalized_latency + 0.2 * normalized_memory;
        Ok(reward.max(0.0).min(1.0))
    }

    pub fn record_episode(&mut self, recall: f32, latency_ms: f32, memory_mb: f32) -> Result<PolicyUpdate> {
        let reward = self.compute_reward(recall, latency_ms, memory_mb)?;
        self.episode_counter += 1;

        let episode = Episode {
            episode_id: self.episode_counter,
            total_recall: recall,
            latency_ms,
            decay_schedule: self.current_schedule,
            memory_used_mb: memory_mb,
            reward,
        };

        self.episode_buffer.push_back(episode);
        if self.episode_buffer.len() > self.max_buffer_size {
            self.episode_buffer.pop_front();
        }

        self.total_reward += reward;

        let old_schedule = self.current_schedule;
        let mut delta = 0.0f32;
        if reward > self.best_reward * 0.9 {
            delta = self.learning_rate * 0.1;
        } else if reward < self.best_reward * 0.5 {
            delta = -self.learning_rate * 0.15;
        }

        let new_schedule = (self.current_schedule + delta).clamp(self.min_schedule, self.max_schedule);
        self.current_schedule = new_schedule;

        if reward > self.best_reward {
            self.best_reward = reward;
            self.best_schedule = new_schedule;
        }

        Ok(PolicyUpdate {
            old_schedule,
            new_schedule,
            improvement: new_schedule - old_schedule,
        })
    }

    pub fn detect_convergence(&self) -> ConvergenceStats {
        let mut converged = false;
        let mut convergence_episode = 0u64;

        if self.episode_buffer.len() >= self.stability_window as usize {
            let recent_count = self.stability_window as usize;
            let recent: Vec<f32> = self.episode_buffer.iter().rev().take(recent_count).map(|e| e.reward).collect();

            let mean = recent.iter().sum::<f32>() / recent.len() as f32;
            let variance = recent.iter().map(|r| (r - mean).powi(2)).sum::<f32>() / recent.len() as f32;

            if variance < self.convergence_threshold {
                converged = true;
                convergence_episode = self.episode_counter;
            }
        }

        ConvergenceStats {
            converged,
            convergence_episode,
            best_reward: self.best_reward,
            stability_window: self.stability_window,
            episodes_to_convergence: if converged { self.episode_counter } else { 0 },
        }
    }

    pub fn get_current_schedule(&self) -> f32 {
        self.current_schedule
    }

    pub fn get_best_schedule(&self) -> f32 {
        self.best_schedule
    }

    pub fn get_episode_count(&self) -> u64 {
        self.episode_counter
    }

    pub fn episode_history(&self) -> Vec<Episode> {
        self.episode_buffer.iter().copied().collect()
    }

    pub fn avg_reward(&self) -> f32 {
        if self.episode_counter > 0 {
            self.total_reward / self.episode_counter as f32
        } else {
            0.0
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        self.episode_buffer.clear();
        self.episode_counter = 0;
        self.total_reward = 0.0;
        self.best_reward = -1.0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_scheduler() -> Result<()> {
        let scheduler = RLScheduler::new(0.5, 0.1, 0.01)?;
        assert_eq!(scheduler.current_schedule, 0.5);
        Ok(())
    }

    #[test]
    fn test_invalid_initial_schedule() {
        let result = RLScheduler::new(1.5, 0.1, 0.01);
        assert!(result.is_err());
    }

    #[test]
    fn test_compute_reward() -> Result<()> {
        let scheduler = RLScheduler::new(0.5, 0.1, 0.01)?;
        let reward = scheduler.compute_reward(0.95, 50.0, 256.0)?;
        assert!((0.0..=1.0).contains(&reward));
        Ok(())
    }

    #[test]
    fn test_record_episode() -> Result<()> {
        let mut scheduler = RLScheduler::new(0.5, 0.1, 0.01)?;
        let update = scheduler.record_episode(0.9, 50.0, 256.0)?;
        assert_eq!(scheduler.episode_counter, 1);
        assert!(update.old_schedule > 0.0);
        Ok(())
    }

    #[test]
    fn test_detect_convergence() -> Result<()> {
        let mut scheduler = RLScheduler::new(0.5, 0.01, 0.05)?;
        for _ in 0..30 {
            scheduler.record_episode(0.85, 50.0, 256.0)?;
        }
        let stats = scheduler.detect_convergence();
        assert!(stats.best_reward > 0.0);
        Ok(())
    }

    #[test]
    fn test_reset() -> Result<()> {
        let mut scheduler = RLScheduler::new(0.5, 0.1, 0.01)?;
        for _ in 0..5 {
            scheduler.record_episode(0.8, 50.0, 256.0)?;
        }
        assert!(scheduler.episode_counter > 0);
        scheduler.reset()?;
        assert_eq!(scheduler.episode_counter, 0);
        Ok(())
    }
}
