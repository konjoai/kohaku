use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub struct ThresholdEvent {
    pub threshold: f32,
    pub recall_rate: f32,
    pub memory_growth: f32,
}

#[derive(Debug)]
pub struct AdaptiveLearning {
    current_threshold: f32,
    min_threshold: f32,
    max_threshold: f32,
    learning_rate: f32,
    events: VecDeque<ThresholdEvent>,
    max_history: usize,
    success_count: u64,
    total_queries: u64,
}

impl AdaptiveLearning {
    pub fn new(initial_threshold: f32) -> Self {
        assert!(
            (0.0..=1.0).contains(&initial_threshold),
            "threshold must be in [0, 1]"
        );
        Self {
            current_threshold: initial_threshold,
            min_threshold: 0.01,
            max_threshold: 0.99,
            learning_rate: 0.1,
            events: VecDeque::new(),
            max_history: 100,
            success_count: 0,
            total_queries: 0,
        }
    }

    pub fn record_query_outcome(&mut self, success: bool, recall_rate: f32, memory_growth: f32) {
        if !recall_rate.is_finite() || !memory_growth.is_finite() {
            return;
        }

        self.total_queries += 1;
        if success {
            self.success_count += 1;
        }

        let event = ThresholdEvent {
            threshold: self.current_threshold,
            recall_rate: recall_rate.clamp(0.0, 1.0),
            memory_growth: memory_growth.clamp(0.0, 1.0),
        };

        self.events.push_back(event);
        if self.events.len() > self.max_history {
            self.events.pop_front();
        }
    }

    pub fn update_threshold(&mut self) -> Result<(), String> {
        if self.events.len() < 5 {
            return Ok(());
        }

        let recent: Vec<_> = self.events.iter().rev().take(10).collect();
        if recent.is_empty() {
            return Ok(());
        }

        let avg_recall: f32 = recent.iter().map(|e| e.recall_rate).sum::<f32>() / recent.len() as f32;
        let avg_growth: f32 = recent.iter().map(|e| e.memory_growth).sum::<f32>() / recent.len() as f32;

        let recall_threshold = 0.75;
        let growth_ceiling = 0.5;

        let adjustment = if avg_recall < recall_threshold && avg_growth < growth_ceiling {
            -self.learning_rate
        } else if avg_growth > growth_ceiling {
            self.learning_rate
        } else {
            0.0
        };

        let new_threshold = (self.current_threshold + adjustment).clamp(self.min_threshold, self.max_threshold);

        if (new_threshold - self.current_threshold).abs() > 0.001 {
            self.current_threshold = new_threshold;
        }

        Ok(())
    }

    pub fn current_threshold(&self) -> f32 {
        self.current_threshold
    }

    pub fn set_learning_rate(&mut self, rate: f32) {
        self.learning_rate = rate.clamp(0.01, 0.5);
    }

    pub fn set_threshold_bounds(&mut self, min: f32, max: f32) {
        assert!(min < max && (0.0..=1.0).contains(&min) && (0.0..=1.0).contains(&max));
        self.min_threshold = min;
        self.max_threshold = max;
        self.current_threshold = self.current_threshold.clamp(min, max);
    }

    pub fn success_rate(&self) -> f32 {
        if self.total_queries == 0 {
            return 0.0;
        }
        self.success_count as f32 / self.total_queries as f32
    }

    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    pub fn recent_average_recall(&self) -> f32 {
        if self.events.is_empty() {
            return 0.0;
        }
        let recent: Vec<_> = self.events.iter().rev().take(10).collect();
        recent.iter().map(|e| e.recall_rate).sum::<f32>() / recent.len() as f32
    }

    pub fn convergence_check(&self) -> bool {
        if self.events.len() < 10 {
            return false;
        }
        let recent: Vec<_> = self.events.iter().rev().take(5).collect();
        let thresholds: Vec<f32> = recent.iter().map(|e| e.threshold).collect();
        let max_diff = thresholds
            .windows(2)
            .map(|w| (w[0] - w[1]).abs())
            .fold(0.0f32, f32::max);
        max_diff < 0.001
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() {
        let al = AdaptiveLearning::new(0.5);
        assert!((al.current_threshold() - 0.5).abs() < 0.001);
        assert_eq!(al.event_count(), 0);
    }

    #[test]
    fn test_new_invalid_threshold() {
        let _ = std::panic::catch_unwind(|| AdaptiveLearning::new(1.5));
    }

    #[test]
    fn test_record_query_outcome() {
        let mut al = AdaptiveLearning::new(0.5);
        al.record_query_outcome(true, 0.8, 0.3);
        al.record_query_outcome(false, 0.6, 0.4);

        assert_eq!(al.event_count(), 2);
        assert_eq!(al.success_rate(), 0.5);
    }

    #[test]
    fn test_record_nan_outcome_ignored() {
        let mut al = AdaptiveLearning::new(0.5);
        al.record_query_outcome(true, f32::NAN, 0.3);
        al.record_query_outcome(true, 0.8, f32::NAN);

        assert_eq!(al.event_count(), 0);
    }

    #[test]
    fn test_record_infinite_outcome_ignored() {
        let mut al = AdaptiveLearning::new(0.5);
        al.record_query_outcome(true, f32::INFINITY, 0.3);
        al.record_query_outcome(true, 0.8, f32::INFINITY);

        assert_eq!(al.event_count(), 0);
    }

    #[test]
    fn test_update_threshold_with_low_recall() {
        let mut al = AdaptiveLearning::new(0.8);

        for _ in 0..10 {
            al.record_query_outcome(false, 0.6, 0.2);
        }

        let old_threshold = al.current_threshold();
        al.update_threshold().unwrap();
        let new_threshold = al.current_threshold();

        assert!(new_threshold < old_threshold, "low recall should lower threshold");
    }

    #[test]
    fn test_update_threshold_with_high_growth() {
        let mut al = AdaptiveLearning::new(0.2);

        for _ in 0..10 {
            al.record_query_outcome(true, 0.9, 0.7);
        }

        let old_threshold = al.current_threshold();
        al.update_threshold().unwrap();
        let new_threshold = al.current_threshold();

        assert!(new_threshold > old_threshold, "high growth should raise threshold");
    }

    #[test]
    fn test_convergence_check() {
        let mut al = AdaptiveLearning::new(0.5);

        for _ in 0..15 {
            al.record_query_outcome(true, 0.85, 0.4);
        }

        for _ in 0..10 {
            al.update_threshold().unwrap();
        }

        assert!(al.convergence_check(), "threshold should converge");
    }

    #[test]
    fn test_success_rate_empty() {
        let al = AdaptiveLearning::new(0.5);
        assert_eq!(al.success_rate(), 0.0);
    }

    #[test]
    fn test_set_learning_rate() {
        let mut al = AdaptiveLearning::new(0.5);
        al.set_learning_rate(0.2);

        for _ in 0..10 {
            al.record_query_outcome(false, 0.6, 0.2);
        }

        let old_threshold = al.current_threshold();
        al.update_threshold().unwrap();
        assert!(al.current_threshold() < old_threshold, "low recall should decrease threshold");
    }

    #[test]
    fn test_set_threshold_bounds() {
        let mut al = AdaptiveLearning::new(0.5);
        al.set_threshold_bounds(0.3, 0.7);

        al.record_query_outcome(true, 0.5, 0.5);
        al.record_query_outcome(true, 0.5, 0.5);
        al.record_query_outcome(true, 0.5, 0.5);
        al.record_query_outcome(true, 0.5, 0.5);
        al.record_query_outcome(true, 0.5, 0.5);

        al.update_threshold().unwrap();
        assert!(al.current_threshold() >= 0.3);
        assert!(al.current_threshold() <= 0.7);
    }

    #[test]
    fn test_recent_average_recall_empty() {
        let al = AdaptiveLearning::new(0.5);
        assert_eq!(al.recent_average_recall(), 0.0);
    }

    #[test]
    fn test_recent_average_recall_with_events() {
        let mut al = AdaptiveLearning::new(0.5);
        al.record_query_outcome(true, 0.6, 0.3);
        al.record_query_outcome(true, 0.8, 0.3);
        al.record_query_outcome(true, 1.0, 0.3);

        let avg = al.recent_average_recall();
        assert!((avg - 0.8).abs() < 0.01);
    }

    #[test]
    fn test_max_history_limit() {
        let mut al = AdaptiveLearning::new(0.5);

        for i in 0..150 {
            al.record_query_outcome(i % 2 == 0, 0.7, 0.3);
        }

        assert!(al.event_count() <= 100);
    }

    #[test]
    fn test_update_threshold_insufficient_events() {
        let mut al = AdaptiveLearning::new(0.5);

        for _ in 0..3 {
            al.record_query_outcome(true, 0.8, 0.3);
        }

        let old_threshold = al.current_threshold();
        al.update_threshold().unwrap();

        assert_eq!(al.current_threshold(), old_threshold, "insufficient events should not update");
    }

    #[test]
    fn test_clamping_recall_rate() {
        let mut al = AdaptiveLearning::new(0.5);
        al.record_query_outcome(true, 1.5, 0.3);
        al.record_query_outcome(true, -0.5, 0.3);

        let recent = al.recent_average_recall();
        assert!(recent >= 0.0 && recent <= 1.0);
    }
}
