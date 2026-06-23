// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Models used to store non-linear binary problem solutions.

pub mod borrowed;
pub mod owned;

use crate::example::nonlinear::NonlinearExample;
use crate::kernel::Kernel;
use crate::model::binary::BinaryModel;
use crate::problem::binary::BinaryProblem;

/// A trait for non-linear binary models.
pub trait NonlinearBinaryModel: BinaryModel + BinaryProblem
where
    Self::Example: NonlinearExample,
{
    type Kernel: Kernel<Self::Example>;

    fn kernel(&self) -> &Self::Kernel;
    fn bias(&self) -> f64;

    fn alpha(&self, identifier: &Self::Identifier) -> f64;
}

pub(crate) fn margin_from_supports<'a, E, K, I>(
    kernel: &K,
    bias: f64,
    example: &E,
    supports: I,
) -> f64
where
    E: NonlinearExample + 'a,
    K: Kernel<E>,
    I: IntoIterator<Item = (&'a E, f64)>,
{
    supports.into_iter().fold(bias, |sum, (support, alpha)| {
        sum + alpha * kernel.eval(example, support)
    })
}

pub mod optimizable {
    //! Models used to optimize non-linear binary problem solutions.

    use crate::example::nonlinear::NonlinearExample;
    use crate::model::binary::nonlinear::NonlinearBinaryModel;

    use crate::gradient::nonlinear::NonlinearGradient;
    use crate::heuristic::nonlinear::NonlinearSample;

    /// A trait for optimizable non-linear binary models.
    pub trait OptimizableModel: NonlinearBinaryModel
    where
        Self::Example: NonlinearExample,
    {
        fn update(&mut self, gradient: NonlinearGradient<Self::Identifier>);

        fn sample(&self, identifier: &Self::Identifier) -> NonlinearSample {
            let label = self.label(identifier)
                .expect("identifier is guaranteed valid because it was obtained from this model's identifiers");
            let example = self.example(identifier)
                .expect("identifier is guaranteed valid because it was obtained from this model's identifiers");
            NonlinearSample {
                sign: self.sign(label),
                alpha: self.alpha(identifier),
                margin: self.margin(example),
            }
        }
    }
}
