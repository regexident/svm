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
//! use suvema::svc::SVC;
//! use suvema::kernel::rbf::Kernel as RBF;
//! use vectors::dense::heap::DenseVector;
//! # use suvema::label::multi::Label;
//!
//! // Create training data
//! let examples = vec![
//!     DenseVector::from(vec![0.0, 0.0]),
//!     DenseVector::from(vec![1.0, 1.0]),
//! ];
//! let labels = vec![
//!     Label::Inclusive(0),
//!     Label::Inclusive(1),
//! ];
//!
//! // Train classifier
//! let mut svc = SVC::new(RBF::new(0.5))
//!     .c(1.0)
//!     .tolerance(0.001);
//!
//! svc.fit(examples, labels).unwrap();
//!
//! // Predict
//! let test_example = DenseVector::from(vec![0.5, 0.5]);
//! let (predicted_label, confidence) = svc.predict_one(&test_example).unwrap();
//! ```

use std::collections::HashMap;
use std::fmt;

use crate::cache::hashmap::Cache;
use crate::example::Trait as ExampleTrait;
use crate::heuristic::nonlinear::working_set::Heuristic as WorkingSetHeuristic;
use crate::kernel::Trait as KernelTrait;
use crate::label::multi::Trait as LabelTrait;
use crate::model::binary::Trait as BinaryModelTrait;
use crate::model::multi::one_vs_one::Model as MultiModel;
use crate::optimizer::multi::one_vs_one::Optimizer as MultiOptimizer;
use crate::optimizer::nonlinear::smo::Optimizer as BinaryOptimizer;
use crate::parameters::nonlinear::Parameters;
use crate::policy::nonlinear::simple::Policy;
use crate::problem::multi::owned::Problem;
use crate::step::nonlinear::smo::Step;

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
    fn predict_erased(&self, example: &dyn std::any::Any) -> Result<(Box<dyn std::any::Any>, f64), Error>;
    fn predict_batch_erased(&self, examples: &dyn std::any::Any) -> Result<Vec<(Box<dyn std::any::Any>, f64)>, Error>;
}

/// Concrete model wrapper.
struct ConcreteModel<L, E, K, M>
where
    L: LabelTrait,
    E: ExampleTrait,
    K: KernelTrait<E>,
    M: BinaryModelTrait<Label = L, Example = E>,
{
    model: MultiModel<L, E, K, M>,
    _phantom: std::marker::PhantomData<(L, E)>,
}

impl<L, E, K, M> SVCModel for ConcreteModel<L, E, K, M>
where
    L: LabelTrait + Send + Sync + 'static,
    E: ExampleTrait + Send + Sync + 'static,
    K: KernelTrait<E> + Send + Sync + 'static,
    M: BinaryModelTrait<Label = L, Example = E> + Send + Sync + 'static,
{
    fn predict_erased(&self, example: &dyn std::any::Any) -> Result<(Box<dyn std::any::Any>, f64), Error> {
        let example = example
            .downcast_ref::<E>()
            .ok_or(Error::TypeMismatch)?;
        let (label, confidence) = self.model.predict(example);
        Ok((Box::new(label.clone()), confidence))
    }

    fn predict_batch_erased(&self, examples: &dyn std::any::Any) -> Result<Vec<(Box<dyn std::any::Any>, f64)>, Error> {
        let examples = examples
            .downcast_ref::<Vec<E>>()
            .ok_or(Error::TypeMismatch)?;
        let predictions = self.model.predict_batch(examples);
        Ok(predictions
            .into_iter()
            .map(|(label, conf)| (Box::new(label.clone()) as Box<dyn std::any::Any>, conf))
            .collect())
    }
}

impl<K> SVC<K> {
    /// Creates a new SVC with the given kernel.
    ///
    /// Default parameters:
    /// - C = 1.0 (regularization parameter)
    /// - tolerance = 0.001 (convergence tolerance)
    /// - max_passes = 100 (maximum optimization iterations)
    #[cfg_attr(feature = "inline_it", inline)]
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
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }

    /// Sets the convergence tolerance.
    ///
    /// Smaller values mean more precise solutions but longer training time.
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Sets the maximum number of optimization passes.
    ///
    /// Training will stop after this many iterations even if not converged.
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn max_passes(mut self, max_passes: usize) -> Self {
        self.max_passes = max_passes;
        self
    }

    /// Fits the SVC to training data.
    ///
    /// # Arguments
    ///
    /// * `examples` - Training examples
    /// * `labels` - Corresponding labels for each example
    ///
    /// # Returns
    ///
    /// Returns `Ok(&mut self)` on success, allowing method chaining.
    /// Returns `Err` if examples and labels have different lengths.
    pub fn fit<E, L>(
        &mut self,
        examples: Vec<E>,
        labels: Vec<L>,
    ) -> Result<&mut Self, Error>
    where
        E: ExampleTrait + Clone + Send + Sync + 'static,
        L: LabelTrait + Clone + Send + Sync + 'static,
        K: KernelTrait<E> + Clone + Send + Sync + 'static,
    {
        if examples.len() != labels.len() {
            return Err(Error::MismatchedLengths {
                examples: examples.len(),
                labels: labels.len(),
            });
        }

        if examples.is_empty() {
            return Err(Error::EmptyData);
        }

        // Build problem by grouping examples by label
        let problem = self.build_problem(examples, labels)?;

        // Create optimizer with production defaults
        let heuristic = WorkingSetHeuristic::default();
        let cache = Cache::default();
        let step = Step::new(cache);
        let policy = Policy::new(self.max_passes);
        let binary_optimizer = BinaryOptimizer::new(heuristic, step, policy);
        let mut multi_optimizer = MultiOptimizer::new(binary_optimizer);

        // Train
        let params = Parameters {
            c: self.c,
            tolerance: self.tolerance,
        };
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
    /// Returns the predicted label and a confidence score (0.0 to 1.0).
    ///
    /// # Errors
    ///
    /// Returns `Err(Error::ModelNotTrained)` if `fit` has not been called yet.
    pub fn predict_one<E, L>(&self, example: &E) -> Result<(L, f64), Error>
    where
        E: ExampleTrait + 'static,
        L: LabelTrait + 'static,
    {
        let model = self.model.as_ref().ok_or(Error::ModelNotTrained)?;
        let (label_any, confidence) = model.predict_erased(example as &dyn std::any::Any)?;
        let label = label_any
            .downcast::<L>()
            .map_err(|_| Error::TypeMismatch)?;
        Ok((*label, confidence))
    }

    /// Predicts labels for multiple examples.
    ///
    /// Returns a vector of (label, confidence) pairs.
    ///
    /// # Errors
    ///
    /// Returns `Err(Error::ModelNotTrained)` if `fit` has not been called yet.
    pub fn predict<E, L>(&self, examples: &[E]) -> Result<Vec<(L, f64)>, Error>
    where
        E: ExampleTrait + 'static,
        L: LabelTrait + Clone + 'static,
    {
        let model = self.model.as_ref().ok_or(Error::ModelNotTrained)?;
        let examples_vec: Vec<E> = examples.iter().cloned().collect();
        let predictions = model.predict_batch_erased(&examples_vec as &dyn std::any::Any)?;

        predictions
            .into_iter()
            .map(|(label_any, conf)| {
                let label = label_any
                    .downcast::<L>()
                    .map_err(|_| Error::TypeMismatch)?;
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
    pub fn score<E, L>(&self, examples: &[E], labels: &[L]) -> Result<f64, Error>
    where
        E: ExampleTrait + Clone + 'static,
        L: LabelTrait + PartialEq + Clone + 'static,
    {
        if examples.len() != labels.len() {
            return Err(Error::MismatchedLengths {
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
    ) -> Result<Problem<L, E>, Error>
    where
        E: ExampleTrait,
        L: LabelTrait,
    {
        // Group examples by label
        let mut label_to_examples: HashMap<L, Vec<E>> = HashMap::new();
        for (example, label) in examples.into_iter().zip(labels.into_iter()) {
            label_to_examples
                .entry(label)
                .or_insert_with(Vec::new)
                .push(example);
        }

        // Convert to vector of (label, examples) pairs
        let classes: Vec<(L, Vec<E>)> = label_to_examples.into_iter().collect();

        if classes.len() < 2 {
            return Err(Error::InsufficientClasses(classes.len()));
        }

        Ok(Problem::new(classes))
    }
}

/// Errors that can occur when using SVC.
#[derive(Debug)]
pub enum Error {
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
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::ModelNotTrained => write!(f, "Model has not been trained. Call fit() first."),
            Error::MismatchedLengths { examples, labels } => {
                write!(
                    f,
                    "Examples and labels have different lengths: {} vs {}",
                    examples, labels
                )
            }
            Error::EmptyData => write!(f, "Training data is empty"),
            Error::InsufficientClasses(n) => {
                write!(f, "Insufficient classes: {}. Need at least 2 classes.", n)
            }
            Error::TypeMismatch => write!(f, "Internal type mismatch error"),
        }
    }
}

impl std::error::Error for Error {}

// Preset constructors for common kernels
impl SVC<crate::kernel::linear::Kernel> {
    /// Creates a new SVC with a linear kernel.
    ///
    /// This is equivalent to `SVC::new(kernel::linear::Kernel::default())`.
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn linear() -> Self {
        SVC::new(crate::kernel::linear::Kernel::default())
    }
}

impl SVC<crate::kernel::rbf::Kernel> {
    /// Creates a new SVC with an RBF (Gaussian) kernel.
    ///
    /// # Arguments
    ///
    /// * `sigma` - The bandwidth parameter for the RBF kernel
    ///
    /// This is equivalent to `SVC::new(kernel::rbf::Kernel::new(sigma))`.
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn rbf(sigma: f64) -> Self {
        SVC::new(crate::kernel::rbf::Kernel::new(sigma))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::label::multi::Label;
    use vectors::dense::heap::DenseVector;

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
        let example = DenseVector::from(vec![1.0, 1.0]);
        let result: Result<(Label<i32>, f64), _> = svc.predict_one(&example);
        assert!(matches!(result, Err(Error::ModelNotTrained)));
    }

    #[test]
    fn test_mismatched_lengths() {
        let mut svc = SVC::linear();
        let examples = vec![DenseVector::from(vec![1.0])];
        let labels: Vec<Label<i32>> = vec![Label::Inclusive(0), Label::Inclusive(1)];
        let result = svc.fit(examples, labels);
        assert!(matches!(
            result,
            Err(Error::MismatchedLengths {
                examples: 1,
                labels: 2
            })
        ));
    }

    #[test]
    fn test_empty_data() {
        let mut svc = SVC::linear();
        let examples: Vec<DenseVector<f64>> = vec![];
        let labels: Vec<Label<i32>> = vec![];
        let result = svc.fit(examples, labels);
        assert!(matches!(result, Err(Error::EmptyData)));
    }
}
