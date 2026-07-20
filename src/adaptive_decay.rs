use crate::hypervector::Result;
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct RecallEvent {
    pub age_seconds: u64,
    pub success: bool,
    pub similarity_score: f32,
}

#[derive(Debug, Clone)]
pub struct DecayStats {
    pub total_events: usize,
    pub success_rate: f32,
    pub current_half_life: u64,
    pub event_history_len: usize,
}

pub struct AdaptiveDecayScheduler {
    half_life_seconds: u64,
    success_target: f32,
    learning_rate: f32,
    event_history: VecDeque<RecallEvent>,
    max_history: usize,
}

impl AdaptiveDecayScheduler {
    pub fn new(initial_half_life: u64) -> Self {
        AdaptiveDecayScheduler {
            half_life_seconds: initial_half_life,
            success_target: 0.8,
            learning_rate: 0.01,
            event_history: VecDeque::new(),
            max_history: 10000,
        }
    }

    pub fn record_recall(&mut self, event: RecallEvent) {
        if self.event_history.len() >= self.max_history {
            self.event_history.pop_front();
        }
        self.event_history.push_back(event);
    }

    pub fn update_half_life(&mut self) -> Result<()> {
        if self.event_history.len() < 100 {
            return Ok(());
        }

        let success_count = self.event_history.iter().filter(|e| e.success).count() as f32;
        let current_success_rate = success_count / self.event_history.len() as f32;
        let error = current_success_rate - self.success_target;

        let adjustment_factor = 1.0 + self.learning_rate * error;
        let new_half_life = (self.half_life_seconds as f32 * adjustment_factor) as u64;
        self.half_life_seconds = new_half_life.max(1);

        Ok(())
    }

    pub fn decay_factor(&self, age_seconds: u64) -> f32 {
        let exponent = -(age_seconds as f32 / self.half_life_seconds as f32);
        2.0_f32.powf(exponent)
    }

    pub fn stats(&self) -> DecayStats {
        let success_count = self.event_history.iter().filter(|e| e.success).count() as f32;
        let success_rate = if self.event_history.is_empty() {
            0.0
        } else {
            success_count / self.event_history.len() as f32
        };

        DecayStats {
            total_events: self.event_history.len(),
            success_rate,
            current_half_life: self.half_life_seconds,
            event_history_len: self.event_history.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() {
        let s = AdaptiveDecayScheduler::new(3600);
        assert_eq!(s.half_life_seconds, 3600);
    }

    #[test]
    fn test_record_recall() {
        let mut s = AdaptiveDecayScheduler::new(3600);
        s.record_recall(RecallEvent {
            age_seconds: 100,
            success: true,
            similarity_score: 0.9,
        });
        assert_eq!(s.event_history.len(), 1);
    }

    #[test]
    fn test_decay_factor() {
        let s = AdaptiveDecayScheduler::new(3600);
        let f = s.decay_factor(3600);
        assert!((f - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_decay_zero() {
        let s = AdaptiveDecayScheduler::new(3600);
        let f = s.decay_factor(0);
        assert!((f - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_stats_empty() {
        let s = AdaptiveDecayScheduler::new(3600);
        let st = s.stats();
        assert_eq!(st.total_events, 0);
        assert_eq!(st.success_rate, 0.0);
    }

    #[test]
    fn test_stats_with_events() {
        let mut s = AdaptiveDecayScheduler::new(3600);
        for i in 0..100 {
            s.record_recall(RecallEvent {
                age_seconds: i as u64,
                success: i % 5 != 0,
                similarity_score: 0.8,
            });
        }
        let st = s.stats();
        assert!(st.success_rate > 0.7);
    }

    #[test]
    fn test_update_half_life_insufficient() {
        let mut s = AdaptiveDecayScheduler::new(3600);
        for i in 0..50 {
            s.record_recall(RecallEvent {
                age_seconds: i as u64,
                success: true,
                similarity_score: 0.8,
            });
        }
        let orig = s.half_life_seconds;
        s.update_half_life().unwrap();
        assert_eq!(s.half_life_seconds, orig);
    }

    #[test]
    fn test_convergence() {
        let mut s = AdaptiveDecayScheduler::new(3600);
        for i in 0..150 {
            s.record_recall(RecallEvent {
                age_seconds: (i % 100) as u64,
                success: true,
                similarity_score: 0.85,
            });
        }
        let st = s.stats();
        assert!(st.success_rate > 0.99);
    }

    #[test]
    fn test_history_limit() {
        let mut s = AdaptiveDecayScheduler::new(3600);
        for i in 0..15000 {
            s.record_recall(RecallEvent {
                age_seconds: i as u64,
                success: true,
                similarity_score: 0.8,
            });
        }
        assert!(s.event_history.len() <= 10000);
    }

    #[test]
    fn test_zipfian_pattern() {
        let mut s = AdaptiveDecayScheduler::new(3600);
        for i in 0..1000 {
            let success = (i as f32 / 1000.0).powf(0.5) > 0.5;
            s.record_recall(RecallEvent {
                age_seconds: (i % 100) as u64,
                success,
                similarity_score: 0.75,
            });
        }
        let st = s.stats();
        assert_eq!(st.total_events, 1000);
    }

    #[test]
    fn test_learning_rate() {
        let mut s = AdaptiveDecayScheduler::new(1000);
        for _ in 0..200 {
            s.record_recall(RecallEvent {
                age_seconds: 100,
                success: true,
                similarity_score: 0.9,
            });
        }
        let orig = s.half_life_seconds;
        s.update_half_life().unwrap();
        assert!(s.half_life_seconds > orig);
    }

    #[test]
    fn test_mixed_success() {
        let mut s = AdaptiveDecayScheduler::new(3600);
        for i in 0..200 {
            s.record_recall(RecallEvent {
                age_seconds: i as u64,
                success: i % 3 != 0,
                similarity_score: 0.75 + (i as f32 % 0.2),
            });
        }
        let st = s.stats();
        assert!(st.success_rate > 0.6);
        assert!(st.success_rate < 0.8);
    }
}
