use std::result;

use label::Label as LabelTrait;
use example::Example as ExampleTrait;
use kernel::Kernel as KernelTrait;
use model::binary::Model as BinaryModelTrait;

use super::ModelInput;

pub type Result<M> = result::Result<M, Error>;

#[derive(Debug)]
pub enum Error {
    OverlappingLabels,
}

pub struct Model<L, E, K> {
    labels: (L, L),
    bias: f64,
    supports: Vec<(f64, E)>,
    kernel: K,
}

impl<L, E, K> Model<L, E, K>
where L: LabelTrait, E: ExampleTrait, K: KernelTrait<E> {
    fn new(kernel: K, labels: (L, L), bias: f64, supports: Vec<(f64, E)>) -> Self {
        Model {
            labels: labels,
            bias: bias,
            supports: supports,
            kernel: kernel,
        }
    }
}

impl<L, E, K> Model<L, E, K>
where L: LabelTrait, E: ExampleTrait, K: KernelTrait<E> {
    fn from(input: ModelInput<L, E, K>) -> Result<Self> {
        let supports: Vec<_> = input.examples.into_iter().filter_map(|(alpha, label, example)| {
            let sign: f64 = label.into();
            let signed_alpha = alpha * sign;
            if signed_alpha != 0.0 { Some((signed_alpha, example)) } else { None }
        }).collect();
        Ok(NonLinearBinaryModel::new(input.kernel, input.labels, input.bias, supports))
    }
}

impl<L, E, K> BinaryModelTrait for Model<L, E, K>
where L: LabelTrait, E: ExampleTrait, K: KernelTrait<E> {
    type Kernel = K;
    type Label = L;
    type Example = E;

    fn labels(&self) -> (&L, &L) {
        (&self.labels.0, &self.labels.1)
    }

    fn margin(&self, example: &E) -> f64 {
        let &Model { ref kernel, ref labels, bias, ref supports } = self;
        let _ = labels;
        supports.iter().fold(bias, |sum, &(ref alpha, ref support)| {
            sum + alpha * kernel.eval(example, support)
        })
    }
}
