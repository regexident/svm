// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use crate::example::nonlinear::NonlinearExample;
use crate::model::binary::nonlinear::optimizable::OptimizableModel;
use crate::sampler::Sampler;

use crate::heuristic::nonlinear::{Parameters, SampleSet};

/// Production-quality SMO heuristic implementing working set selection.
///
/// This heuristic follows Platt's Sequential Minimal Optimization algorithm,
/// selecting pairs of Lagrange multipliers that violate KKT conditions and
/// maximize the optimization step size.
///
/// The heuristic uses intelligent pair selection:
/// 1. Select first multiplier (i) that violates KKT conditions
/// 2. Select second multiplier (j) to maximize |E_i - E_j|
///    where E_k = f(x_k) - y_k is the error/margin
///
/// This implementation samples examples to find good pairs rather than
/// examining all examples, providing better performance on large datasets.
pub struct Heuristic {
    /// Counter for round-robin sampling across labels
    label_index: usize,
    /// Counter for attempts to find KKT violators
    attempt_counter: usize,
}

impl Default for Heuristic {
    fn default() -> Self {
        Heuristic {
            label_index: 0,
            attempt_counter: 0,
        }
    }
}

impl Heuristic {
    /// Computes the error E_i = f(x_i) - y_i for a given identifier
    fn compute_error<M>(model: &M, identifier: &M::Identifier) -> f64
    where
        M: OptimizableModel,
        M::Example: NonlinearExample,
    {
        let sample = model.sample(identifier);
        sample.margin - sample.sign
    }

    /// Checks if an identifier violates KKT conditions
    fn violates_kkt<M>(model: &M, identifier: &M::Identifier, parameters: &Parameters) -> bool
    where
        M: OptimizableModel,
        M::Example: NonlinearExample,
    {
        let sample = model.sample(identifier);
        let error = Self::compute_error(model, identifier);
        let r = error * sample.sign;

        // KKT violations:
        // - If alpha < C and y*E < -tol: could increase alpha
        // - If alpha > 0 and y*E > tol: could decrease alpha
        (sample.alpha < parameters.c && r < -parameters.tolerance)
            || (sample.alpha > 0.0 && r > parameters.tolerance)
    }

    /// Finds an identifier that violates KKT conditions by sampling
    fn find_kkt_violator<M>(
        &mut self,
        model: &M,
        parameters: &Parameters,
    ) -> Option<M::Identifier>
    where
        M: OptimizableModel,
        M::Example: NonlinearExample,
    {
        let (lhs_label, rhs_label) = model.labels();
        let labels = [lhs_label, rhs_label];

        // Try sampling from both classes
        for _ in 0..20 {
            // Sample from alternating labels for fairness
            let label = labels[self.label_index & 0b1];
            self.label_index += 1;

            let sampler = model.sampler(label)
                .expect("labels are from model.labels()");
            let candidates = sampler.multi(5.min(sampler.len()));

            for identifier in candidates {
                if Self::violates_kkt(model, &identifier, parameters) {
                    return Some(identifier);
                }
            }
        }

        None
    }

    /// Finds an identifier that violates KKT and is non-bound (0 < alpha < C)
    fn find_nonbound_kkt_violator<M>(
        &mut self,
        model: &M,
        parameters: &Parameters,
    ) -> Option<M::Identifier>
    where
        M: OptimizableModel,
        M::Example: NonlinearExample,
    {
        let (lhs_label, rhs_label) = model.labels();
        let labels = [lhs_label, rhs_label];

        // Try sampling from both classes
        for _ in 0..20 {
            let label = labels[self.label_index & 0b1];
            self.label_index += 1;

            let sampler = model.sampler(label)
                .expect("labels are from model.labels()");
            let candidates = sampler.multi(5.min(sampler.len()));

            for identifier in candidates {
                let sample = model.sample(&identifier);

                // Only examine non-bound examples
                if sample.alpha > 0.0 && sample.alpha < parameters.c {
                    if Self::violates_kkt(model, &identifier, parameters) {
                        return Some(identifier);
                    }
                }
            }
        }

        None
    }

    /// Finds the identifier from a sampler that best pairs with i
    /// by maximizing |E_i - E_j|
    fn find_best_pair<M>(
        model: &M,
        error_i: f64,
        sampler: &M::Sampler,
    ) -> Option<M::Identifier>
    where
        M: OptimizableModel,
        M::Example: NonlinearExample,
    {
        let mut best_id = None;
        let mut best_delta = 0.0;

        // Sample candidates to find j that maximizes |E_i - E_j|
        let num_samples = sampler.len().min(10);
        let candidates = sampler.multi(num_samples);

        for j in candidates {
            let error_j = Self::compute_error(model, &j);
            let delta = (error_i - error_j).abs();

            if delta > best_delta {
                best_delta = delta;
                best_id = Some(j);
            }
        }

        best_id
    }
}

impl<M> super::Heuristic<M> for Heuristic
where
    M: OptimizableModel,
    M::Example: NonlinearExample,
{
    fn apply(&mut self, model: &M, parameters: &Parameters) -> Option<SampleSet<M::Identifier>> {
        // Alternate between examining all examples and non-bound examples
        // every 10 attempts
        let examine_all = (self.attempt_counter / 10) % 2 == 0;
        self.attempt_counter += 1;

        // First choice: find i that violates KKT conditions
        let i = if examine_all {
            self.find_kkt_violator(model, parameters)?
        } else {
            // Try non-bound first, fall back to all if none found
            self.find_nonbound_kkt_violator(model, parameters)
                .or_else(|| self.find_kkt_violator(model, parameters))?
        };

        let sample_i = model.sample(&i);
        let error_i = Self::compute_error(model, &i);

        // Second choice: find j that maximizes |E_i - E_j|
        // Try both labels to find the best pairing
        let (lhs_label, rhs_label) = model.labels();
        let lhs_sampler = model.sampler(lhs_label)
            .expect("labels are from model.labels()");
        let rhs_sampler = model.sampler(rhs_label)
            .expect("labels are from model.labels()");

        let j_from_lhs = Self::find_best_pair(model, error_i, &lhs_sampler);
        let j_from_rhs = Self::find_best_pair(model, error_i, &rhs_sampler);

        // Pick the j with larger error delta
        let j = match (j_from_lhs, j_from_rhs) {
            (Some(j_lhs), Some(j_rhs)) => {
                let error_lhs = Self::compute_error(model, &j_lhs);
                let error_rhs = Self::compute_error(model, &j_rhs);
                let delta_lhs = (error_i - error_lhs).abs();
                let delta_rhs = (error_i - error_rhs).abs();

                if delta_lhs > delta_rhs {
                    j_lhs
                } else {
                    j_rhs
                }
            }
            (Some(j), None) | (None, Some(j)) => j,
            (None, None) => {
                // Fallback: just pick a random example from opposite class
                let label_i = model.label(&i)
                    .expect("identifier is from model.sample()");
                let opposite_label = if *label_i == *lhs_label {
                    rhs_label
                } else {
                    lhs_label
                };
                let opposite_sampler = model.sampler(opposite_label)
                    .expect("labels are from model.labels()");
                opposite_sampler.one()
            }
        };

        let sample_j = model.sample(&j);

        Some(SampleSet::new((i, j), (sample_i, sample_j)))
    }
}
