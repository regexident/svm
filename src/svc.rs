// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! High-level Support Vector Classifier (SVC) API.
//!
//! This module provides a scikit-learn-style API for SVM classification,
//! making it easy to train and predict with SVMs using sensible defaults.
//!
//! # Examples
//!
//! ```
//! use suvema::label::multi::MultiClassLabel;
//! use suvema::svc::SVC;
//! use suvema::kernel::rbf::RbfKernel as RBF;
//! use suvema::dense_vec;
//!
//! // Create training data
//! let examples = vec![
//!     dense_vec![0.0, 0.0],
//!     dense_vec![1.0, 1.0],
//! ];
//! let labels = vec![
//!     MultiClassLabel::Inclusive(0),
//!     MultiClassLabel::Inclusive(1),
//! ];
//!
//! // Train classifier
//! let mut svc = SVC::new(RBF::new(0.5))
//!     .c(1.0)
//!     .tolerance(0.001);
//! ```

use std::collections::HashMap;
use std::fmt;

use crate::cache::hashmap::HashMapCache;
use crate::example::Example;
use crate::heuristic::nonlinear::working_set::WorkingSetHeuristic;
use crate::kernel::Kernel;
use crate::label::multi::MultiLabel;
use crate::model::binary::BinaryModel;
use crate::model::multi::one_vs_one::OneVsOneMultiModel as MultiModel;
use crate::optimizer::multi::one_vs_one::OneVsOneOptimizer;
use crate::optimizer::nonlinear::smo::SmoOptimizer;
use crate::parameters::nonlinear::NonlinearParameters;
use crate::policy::nonlinear::simple::SimpleNonlinearPolicy;
use crate::problem::multi::owned::OwnedMultiProblem;
use crate::step::nonlinear::smo::SmoStep;

/// High-level Support Vector Classifier.
///
/// Provides a simple, sklearn-style API for SVM classification.
/// Uses one-vs-one strategy for multi-class problems.
pub struct SVC<K> {
    kernel: K,
    c: f64,
    tolerance: f64,
    max_passes: usize,
    model: Option<Box<dyn SVCModel>>,
}

/// Type-erased model trait for internal use.
trait SVCModel: Send + Sync {
    fn predict_erased(
        &self,
        example: &dyn std::any::Any,
    ) -> Result<(Box<dyn std::any::Any>, f64), SvcError>;
    #[allow(clippy::type_complexity)]
    fn predict_batch_erased(
        &self,
        examples: &dyn std::any::Any,
    ) -> Result<Vec<(Box<dyn std::any::Any>, f64)>, SvcError>;
}

/// Concrete model wrapper.
struct ConcreteModel<L, E, K, M>
where
    L: MultiLabel,
    E: Example,
    K: Kernel<E>,
    M: BinaryModel<Label = L, Example = E>,
{
    model: MultiModel<L, E, K, M>,
    _phantom: std::marker::PhantomData<(L, E)>,
}

impl<L, E, K, M> SVCModel for ConcreteModel<L, E, K, M>
where
    L: MultiLabel + fmt::Debug + Send + Sync + 'static,
    E: Example + Send + Sync + 'static,
    K: Kernel<E> + Send + Sync + 'static,
    M: BinaryModel<Label = L, Example = E> + Send + Sync + 'static,
{
    fn predict_erased(
        &self,
        example: &dyn std::any::Any,
    ) -> Result<(Box<dyn std::any::Any>, f64), SvcError> {
        let example = example.downcast_ref::<E>().ok_or(SvcError::TypeMismatch)?;
        let (label, confidence) = self
            .model
            .predict(example)
            .ok_or(SvcError::ModelNotTrained)?;
        Ok((Box::new(label.clone()), confidence))
    }

    fn predict_batch_erased(
        &self,
        examples: &dyn std::any::Any,
    ) -> Result<Vec<(Box<dyn std::any::Any>, f64)>, SvcError> {
        let examples = examples
            .downcast_ref::<Vec<E>>()
            .ok_or(SvcError::TypeMismatch)?;
        let predictions = self.model.predict_batch(examples);
        predictions
            .into_iter()
            .map(|pred| {
                let (label, conf) = pred.ok_or(SvcError::ModelNotTrained)?;
                Ok((Box::new(label.clone()) as Box<dyn std::any::Any>, conf))
            })
            .collect()
    }
}

impl<K> SVC<K> {
    /// Creates a new SVC with the given kernel.
    ///
    /// Default parameters:
    /// - C = 1.0 (regularization parameter)
    /// - tolerance = 0.001 (convergence tolerance)
    /// - max_passes = 100 (maximum optimization iterations)
    pub fn new(kernel: K) -> Self {
        SVC {
            kernel,
            c: 1.0,
            tolerance: 0.001,
            max_passes: 100,
            model: None,
        }
    }

    /// Sets the regularization parameter C.
    ///
    /// Higher values of C give less regularization (fit training data more closely).
    /// Lower values give more regularization (more generalization).
    pub fn c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }

    /// Sets the convergence tolerance.
    ///
    /// Smaller values mean more precise solutions but longer training time.
    pub fn tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Sets the maximum number of optimization passes.
    ///
    /// Training will stop after this many iterations even if not converged.
    pub fn max_passes(mut self, max_passes: usize) -> Self {
        self.max_passes = max_passes;
        self
    }

    /// Fits the SVC to training data.
    ///
    /// Accepts training `examples` and their corresponding `labels`.
    /// Returns `Ok(&mut self)` on success (allowing method chaining), or `Err` if
    /// examples and labels have different lengths or the data is empty.
    pub fn fit<E, L>(&mut self, examples: Vec<E>, labels: Vec<L>) -> Result<&mut Self, SvcError>
    where
        E: Example + Clone + Send + Sync + 'static,
        L: MultiLabel + Clone + fmt::Debug + Ord + Send + Sync + 'static,
        K: Kernel<E> + Clone + Send + Sync + 'static,
    {
        if examples.len() != labels.len() {
            return Err(SvcError::MismatchedLengths {
                examples: examples.len(),
                labels: labels.len(),
            });
        }

        if examples.is_empty() {
            return Err(SvcError::EmptyData);
        }

        // Build problem by grouping examples by label
        let problem = self.build_problem(examples, labels)?;

        // Create optimizer with production defaults
        let heuristic = WorkingSetHeuristic::default();
        let cache = HashMapCache::default();
        let step = SmoStep::new(cache);
        let policy = SimpleNonlinearPolicy::new(self.max_passes);
        let binary_optimizer = SmoOptimizer::new(heuristic, step, policy);
        let mut multi_optimizer = OneVsOneOptimizer::new(binary_optimizer);

        // Train
        let params = NonlinearParameters::new(2, self.c, self.tolerance)
            .map_err(|e| SvcError::InvalidParameters(e.to_string()))?;
        let trained_model = multi_optimizer.optimize(&problem, self.kernel.clone(), params);

        // Store type-erased model
        self.model = Some(Box::new(ConcreteModel {
            model: trained_model,
            _phantom: std::marker::PhantomData,
        }));

        Ok(self)
    }

    /// Predicts the label for a single example.
    ///
    /// Returns the predicted label and the unsigned SVM margin (unbounded, kernel-dependent).
    ///
    /// # Errors
    ///
    /// Returns `Err(SvcError::ModelNotTrained)` if `fit` has not been called yet.
    pub fn predict_one<E, L>(&self, example: &E) -> Result<(L, f64), SvcError>
    where
        E: Example + 'static,
        L: MultiLabel + 'static,
    {
        let model = self.model.as_ref().ok_or(SvcError::ModelNotTrained)?;
        let (label_any, confidence) = model.predict_erased(example as &dyn std::any::Any)?;
        let label = label_any
            .downcast::<L>()
            .map_err(|_| SvcError::TypeMismatch)?;
        Ok((*label, confidence))
    }

    /// Predicts labels for multiple examples.
    ///
    /// Returns a vector of (label, confidence) pairs.
    ///
    /// # Errors
    ///
    /// Returns `Err(SvcError::ModelNotTrained)` if `fit` has not been called yet.
    pub fn predict<E, L>(&self, examples: &[E]) -> Result<Vec<(L, f64)>, SvcError>
    where
        E: Example + 'static,
        L: MultiLabel + Clone + 'static,
    {
        let model = self.model.as_ref().ok_or(SvcError::ModelNotTrained)?;
        let examples_vec: Vec<E> = examples.to_vec();
        let predictions = model.predict_batch_erased(&examples_vec as &dyn std::any::Any)?;

        predictions
            .into_iter()
            .map(|(label_any, conf)| {
                let label = label_any
                    .downcast::<L>()
                    .map_err(|_| SvcError::TypeMismatch)?;
                Ok((*label, conf))
            })
            .collect()
    }

    /// Computes the accuracy on test data.
    ///
    /// Returns the fraction of correctly predicted labels (0.0 to 1.0).
    ///
    /// # Errors
    ///
    /// Returns an error if prediction fails or if examples and labels have different lengths.
    pub fn score<E, L>(&self, examples: &[E], labels: &[L]) -> Result<f64, SvcError>
    where
        E: Example + Clone + 'static,
        L: MultiLabel + PartialEq + Clone + 'static,
    {
        if examples.len() != labels.len() {
            return Err(SvcError::MismatchedLengths {
                examples: examples.len(),
                labels: labels.len(),
            });
        }

        let predictions = self.predict::<E, L>(examples)?;
        let correct = predictions
            .iter()
            .zip(labels.iter())
            .filter(|((pred, _), true_label)| pred == *true_label)
            .count();
        Ok(correct as f64 / labels.len() as f64)
    }

    /// Helper to build a multi-class problem from examples and labels.
    fn build_problem<E, L>(
        &self,
        examples: Vec<E>,
        labels: Vec<L>,
    ) -> Result<OwnedMultiProblem<L, E>, SvcError>
    where
        E: Example,
        L: MultiLabel,
    {
        // Group examples by label
        let mut label_to_examples: HashMap<L, Vec<E>> = HashMap::new();
        for (example, label) in examples.into_iter().zip(labels) {
            label_to_examples.entry(label).or_default().push(example);
        }

        // Convert to vector of (label, examples) pairs
        let classes: Vec<(L, Vec<E>)> = label_to_examples.into_iter().collect();

        if classes.len() < 2 {
            return Err(SvcError::InsufficientClasses(classes.len()));
        }

        Ok(OwnedMultiProblem::new(classes))
    }
}

/// Errors that can occur when using SVC.
#[derive(Debug)]
pub enum SvcError {
    /// Model has not been trained yet (call `fit` first).
    ModelNotTrained,
    /// Examples and labels have different lengths.
    MismatchedLengths { examples: usize, labels: usize },
    /// Training data is empty.
    EmptyData,
    /// Insufficient classes for multi-class classification (need at least 2).
    InsufficientClasses(usize),
    /// Internal type mismatch error.
    TypeMismatch,
    /// Invalid training parameters.
    InvalidParameters(String),
}

impl fmt::Display for SvcError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            SvcError::ModelNotTrained => write!(f, "Model has not been trained. Call fit() first."),
            SvcError::MismatchedLengths { examples, labels } => {
                write!(
                    f,
                    "Examples and labels have different lengths: {} vs {}",
                    examples, labels
                )
            }
            SvcError::EmptyData => write!(f, "Training data is empty"),
            SvcError::InsufficientClasses(n) => {
                write!(f, "Insufficient classes: {}. Need at least 2 classes.", n)
            }
            SvcError::TypeMismatch => write!(f, "Internal type mismatch error"),
            SvcError::InvalidParameters(msg) => write!(f, "Invalid parameters: {}", msg),
        }
    }
}

impl std::error::Error for SvcError {}

// Preset constructors for common kernels
impl SVC<crate::kernel::linear::LinearKernel> {
    /// Creates a new SVC with a linear kernel.
    ///
    /// This is equivalent to `SVC::new(kernel::linear::LinearKernel::default())`.
    pub fn linear() -> Self {
        SVC::new(crate::kernel::linear::LinearKernel::default())
    }
}

impl SVC<crate::kernel::rbf::RbfKernel> {
    /// Creates a new SVC with an RBF (Gaussian) kernel and given bandwidth `sigma`.
    ///
    /// This is equivalent to `SVC::new(kernel::rbf::RbfKernel::new(sigma))`.
    pub fn rbf(sigma: f64) -> Self {
        SVC::new(crate::kernel::rbf::RbfKernel::new(sigma))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::label::multi::MultiClassLabel;
    use vectors::dense::DenseVec;

    #[test]
    fn test_svc_creation() {
        let _svc = SVC::linear();
        let _svc = SVC::rbf(0.5);
    }

    #[test]
    fn test_parameter_setting() {
        let svc = SVC::linear().c(2.0).tolerance(0.0001).max_passes(200);
        assert_eq!(svc.c, 2.0);
        assert_eq!(svc.tolerance, 0.0001);
        assert_eq!(svc.max_passes, 200);
    }

    #[test]
    fn test_predict_before_fit() {
        let svc = SVC::linear();
        let example = dense_vec![1.0, 1.0];
        let result: Result<(MultiClassLabel<i32>, f64), _> = svc.predict_one(&example);
        assert!(matches!(result, Err(SvcError::ModelNotTrained)));
    }

    #[test]
    fn test_mismatched_lengths() {
        let mut svc = SVC::linear();
        let examples = vec![dense_vec![1.0]];
        let labels: Vec<MultiClassLabel<i32>> =
            vec![MultiClassLabel::Inclusive(0), MultiClassLabel::Inclusive(1)];
        let result = svc.fit(examples, labels);
        assert!(matches!(
            result,
            Err(SvcError::MismatchedLengths {
                examples: 1,
                labels: 2
            })
        ));
    }

    #[test]
    fn test_empty_data() {
        let mut svc = SVC::linear();
        let examples: Vec<DenseVec<f64>> = vec![];
        let labels: Vec<MultiClassLabel<i32>> = vec![];
        let result = svc.fit(examples, labels);
        assert!(matches!(result, Err(SvcError::EmptyData)));
    }
}
