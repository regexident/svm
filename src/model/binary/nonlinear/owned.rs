use std::ops::Range;
use std::fmt;

use example::nonlinear::Trait as ExampleTrait;
use kernel::Trait as KernelTrait;
use model::binary::Trait as ModelTrait;
use model::binary::nonlinear::Trait as NonlinearModelTrait;
use problem::binary::Trait as ProblemTrait;

pub struct Model<E, K> {
    kernel: K,
    bias: f64,
    supports: Vec<(E, f64)>,
}

impl<E, K> NonlinearModelTrait for Model<E, K>
    where E: ExampleTrait,
          K: KernelTrait<E>
{
    type Example = E;
    type Kernel = K;
    type Identifier = usize;
    type Identifiers = Range<usize>;

    #[inline]
    fn new<P>(kernel: Self::Kernel, problem: &P) -> Self
        where P: ProblemTrait<Example = Self::Example>
    {
        Model::new_with(kernel, problem, 0.0, vec![])
    }

    #[inline]
    fn new_with<P, I>(kernel: Self::Kernel, problem: &P, bias: f64, supports: I) -> Self
        where P: ProblemTrait<Example = Self::Example>,
              I: IntoIterator<Item = (P::Identifier, f64)>
    {
        let supports: Vec<_> = supports.into_iter()
            .map(|(identifier, alpha)| (problem.example(&identifier).clone(), alpha))
            .collect();
        Model {
            kernel: kernel,
            bias: bias,
            supports: supports,
        }
    }

    #[inline]
    fn update<P, I>(mut self, kernel: Self::Kernel, problem: &P, bias: f64, supports: I) -> Self
        where P: ProblemTrait<Example = Self::Example>,
              I: IntoIterator<Item = (P::Identifier, f64)>
    {
        let supports: Vec<_> = supports.into_iter()
            .map(|(identifier, alpha)| (problem.example(&identifier).clone(), alpha))
            .collect();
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

impl<E, K> ModelTrait<E> for Model<E, K>
    where E: ExampleTrait,
          K: KernelTrait<E>
{
    #[inline]
    fn margin(&self, example: &E) -> f64 {
        let &Model { ref kernel, bias, ref supports } = self;
        supports.into_iter().fold(bias, |sum, &(ref support, ref alpha)| {
            sum + alpha * kernel.eval(example, support)
        })
    }
}

impl<E, K> Default for Model<E, K>
    where E: ExampleTrait,
          K: KernelTrait<E> + Default
{
    #[inline]
    fn default() -> Self {
        Model {
            kernel: K::default(),
            bias: 0.0,
            supports: vec![],
        }
    }
}

impl<E, K> fmt::Debug for Model<E, K>
    where E: ExampleTrait + fmt::Debug,
          K: KernelTrait<E> + fmt::Debug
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
