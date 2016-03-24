use example::nonlinear::Trait as NonLinearExampleTrait;
use model::Trait as ModelTrait;
use model::binary::Trait as BinaryModelTrait;
use model::binary::nonlinear::Trait as BinaryNonlinearModelTrait;
use kernel::Trait as KernelTrait;
use example_set::Trait as ExampleSetTrait;

use label::binary::Label as BinaryLabel;

use std::fmt;
use std::collections::HashMap;

pub struct Model<K, S>
    where S: ExampleSetTrait
{
    kernel: K,
    bias: f64,
    supports: S,
    alphas: HashMap<S::Identifier, f64>,
}

impl<K, S> ModelTrait for Model<K, S> where S: ExampleSetTrait
{
    type Label = BinaryLabel;
    type Example = S::Example;
}

impl<K, S> BinaryModelTrait for Model<K, S>
    where K: KernelTrait<S::Example>,
          S: ExampleSetTrait,
          S::Example: NonLinearExampleTrait
{
    fn margin(&self, example: &S::Example) -> f64 {
        let &Model { ref kernel, bias, ref supports, ref alphas } = self;
        supports.identifiers().into_iter().fold(bias, |sum, identifier| {
            let support = supports.get(&identifier);
            let alpha = alphas[&identifier];
            sum + alpha * kernel.eval(example, support)
        })
    }
}

impl<K, S> BinaryNonlinearModelTrait for Model<K, S>
    where K: KernelTrait<S::Example>,
          S: ExampleSetTrait,
          S::Example: NonLinearExampleTrait
{
    type Kernel = K;
    type ExampleSet = S;

    fn new<I>(kernel: Self::Kernel) -> Self {
        let bias = 0.0;
        let supports = Self::ExampleSet::new();
        let alphas = ;
        Model::new_with<I>(kernel, bias: f64, supports: Self::ExampleSet, alphas: I)
    }

    fn new_with<I>(kernel: Self::Kernel, bias: f64, supports: Self::ExampleSet, alphas: I) -> Self
        where I: IntoIterator<Item = (S::Identifier, f64)>
    {
        Model {
            kernel: kernel,
            bias: bias,
            supports: supports,
            alphas: alphas.into_iter().collect(),
        }
    }

    fn kernel(&self) -> &Self::Kernel {
        &self.kernel
    }

    fn bias(&self) -> f64 {
        self.bias
    }

    fn supports(&self) -> &Self::ExampleSet {
        &self.supports
    }

    fn alpha(&self, identifier: &<Self::ExampleSet as ExampleSetTrait>::Identifier) -> f64 {
        self.alphas[identifier]
    }
}

impl<K, S> fmt::Debug for Model<K, S>
    where K: KernelTrait<S::Example> + fmt::Debug,
          S: ExampleSetTrait + fmt::Debug,
          S::Identifier: fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "kernel: {:?}, ", self.kernel);
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "supports: {:?}", self.supports);
        let _ = write!(f, "alphas: {:?}", self.alphas);
        let _ = write!(f, " }}");
        Ok(())
    }
}
