use example::vector::nonlinear::Trait as NonLinearExampleTrait;
use kernel::Trait as KernelTrait;
use model::binary::Trait as BinaryModelTrait;

pub trait Trait: BinaryModelTrait
where Self::Example: NonLinearExampleTrait {
    type Kernel: KernelTrait<Self::Example>;
    fn new(kernel: Self::Kernel, bias: f64, supports: Vec<(f64, Self::Example)>) -> Self;
}

pub struct Model<E, K> {
    bias: f64,
    supports: Vec<(f64, E)>,
    kernel: K,
}

impl<E, K> BinaryModelTrait for Model<E, K>
where E: NonLinearExampleTrait, K: KernelTrait<E> {
    type Example = E;

    fn margin(&self, example: &E) -> f64 {
        let &Model { ref kernel, bias, ref supports } = self;
        supports.iter().fold(bias, |sum, &(ref alpha, ref support)| {
            sum + alpha * kernel.eval(example, support)
        })
    }
}

impl<E, K> Trait for Model<E, K>
where E: NonLinearExampleTrait, K: KernelTrait<E> {
    type Kernel = K;

    fn new(kernel: K, bias: f64, supports: Vec<(f64, E)>) -> Self {
        Model {
            bias: bias,
            supports: supports,
            kernel: kernel,
        }
    }
}
