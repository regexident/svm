use std::ops::Range;
use std::fmt;

pub use example::nonlinear::Trait as NonLinearExampleTrait;
pub use kernel::Trait as KernelTrait;
pub use model::Trait as ModelTrait;
pub use model::binary::Trait as BinaryModelTrait;
pub use model::binary::nonlinear::Trait as BinaryNonlinearModelTrait;
pub use problem::binary::Trait as BinaryProblemTrait;

use label::binary::Label as BinaryLabel;

pub struct Model<K, E>
    where E: NonLinearExampleTrait
{
    kernel: K,
    bias: f64,
    supports: Vec<(E, f64)>,
}

impl<K, E> ModelTrait for Model<K, E>
    where E: NonLinearExampleTrait
{
    type Label = BinaryLabel;
    type Example = E;
}

impl<K, E> BinaryModelTrait for Model<K, E>
    where K: KernelTrait<E>,
          E: NonLinearExampleTrait
{
    fn margin(&self, example: &E) -> f64 {
        let &Model { ref kernel, bias, ref supports } = self;
        supports.into_iter().fold(bias, |sum, &(ref support, ref alpha)| {
            sum + alpha * kernel.eval(example, support)
        })
    }
}

impl<K, E> BinaryNonlinearModelTrait for Model<K, E>
    where K: KernelTrait<E>,
          E: NonLinearExampleTrait
{
    type NonLinearExample = Self::Example;
    type Kernel = K;
    type Identifier = usize;
    type Identifiers = Range<usize>;

    #[inline]
    fn new<P>(kernel: Self::Kernel, problem: &P) -> Self
        where P: BinaryProblemTrait<Example = Self::NonLinearExample>
    {
        Model::new_with(kernel, problem, 0.0, vec![])
    }

    #[inline]
    #[cfg_attr(rustfmt, rustfmt_skip)]
    fn new_with<P, I>(kernel: Self::Kernel, problem: &P, bias: f64, supports: I) -> Self
        where P: BinaryProblemTrait<Example = Self::NonLinearExample>,
              I: IntoIterator<Item = (P::Identifier, f64)>
    {
        let supports: Vec<_> = supports.into_iter().map(|(identifier, alpha)| {
            (problem.example(&identifier).clone(), alpha)
        }).collect();
        Model {
            kernel: kernel,
            bias: bias,
            supports: supports,
        }
    }

    #[inline]
    #[cfg_attr(rustfmt, rustfmt_skip)]
    fn update<P, I>(mut self, kernel: Self::Kernel, problem: &P, bias: f64, supports: I) -> Self
        where P: BinaryProblemTrait<Example = Self::NonLinearExample>,
              I: IntoIterator<Item = (P::Identifier, f64)>
    {
        let supports: Vec<_> = supports.into_iter().map(|(identifier, alpha)| {
            (problem.example(&identifier).clone(), alpha)
        }).collect();
        self.kernel = kernel;
        self.bias = bias;
        self.supports = supports;
        self
    }

    #[inline]
    fn kernel(&self) -> &Self::Kernel {
        &self.kernel
    }

    #[inline]
    fn bias(&self) -> f64 {
        self.bias
    }

    #[inline]
    fn identifiers(&self) -> Self::Identifiers {
        0..(self.supports.len())
    }

    #[inline]
    fn support(&self, identifier: &Self::Identifier) -> &(Self::Example, f64) {
        &self.supports[*identifier]
    }
}

impl<K, E> fmt::Debug for Model<K, E>
    where K: KernelTrait<E> + fmt::Debug,
          E: NonLinearExampleTrait + fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "kernel: {:?}, ", self.kernel);
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "supports: {:?}", self.supports);
        let _ = write!(f, " }}");
        Ok(())
    }
}
