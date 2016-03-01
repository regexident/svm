use example::vector::nonlinear::Trait as NonLinearExampleTrait;
use kernel::Trait as KernelTrait;
use model::Trait as ModelTrait;
use model::binary::Trait as BinaryModelTrait;

use label::binary::Label as BinaryLabel;

use std::fmt;

pub trait Trait: BinaryModelTrait
where Self::Example: NonLinearExampleTrait {
    type Kernel: KernelTrait<Self::Example>;
    fn new(kernel: Self::Kernel, bias: f64, supports: Vec<(f64, Self::Example)>) -> Self;

    fn kernel(&self) -> &Self::Kernel;
    fn bias(&self) -> f64;
    fn supports(&self) -> &[(f64, Self::Example)];
}

pub struct Model<K, E> {
    kernel: K,
    bias: f64,
    supports: Vec<(f64, E)>,
}

impl<K, E> ModelTrait for Model<K, E> where E: NonLinearExampleTrait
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
        supports.iter().fold(bias, |sum, &(ref alpha, ref support)| {
            sum + alpha * kernel.eval(example, support)
        })
    }
}

impl<K, E> Trait for Model<K, E>
    where K: KernelTrait<E>,
          E: NonLinearExampleTrait
{
    type Kernel = K;

    fn new(kernel: K, bias: f64, supports: Vec<(f64, E)>) -> Self {
        Model {
            kernel: kernel,
            bias: bias,
            supports: supports,
        }
    }

    fn kernel(&self) -> &Self::Kernel {
        &self.kernel
    }

    fn bias(&self) -> f64 {
        self.bias
    }

    fn supports(&self) -> &[(f64, Self::Example)] {
        &self.supports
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
        let _ = write!(f, "supports: [");
        let mut first = true;
        for &(ref alpha, ref support) in self.supports.iter() {
            try! {
                if !first { write!(f, ", {:?}: {}", support, alpha) }
                else { write!(f, "{:?}: {}", support, alpha) }
            }
            first = false;
        }
        let _ = write!(f, "]");
        let _ = write!(f, " }}");
        Ok(())
    }
}
