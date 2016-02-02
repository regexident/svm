use kernel::Kernel as KernelTrait;
use label::Label as LabelTrait;
use example::Example as ExampleTrait;

use label::binary::Label as BinaryLabel;
use solver::binary::SolverOutput;

pub struct ModelInput<K, L, E>
where K: KernelTrait, L: LabelTrait, E: ExampleTrait {
    pub bias: f64,
    pub alphas: Vec<f64>,
    pub kernel: K,
    pub labels: (L, L),
    pub examples: Vec<(BinaryLabel, E)>,
}

impl<K, L, E> From<SolverOutput<K, L, E>> for ModelInput<K, L, E>
where K: KernelTrait, L: LabelTrait, E: ExampleTrait {
    fn from(solver_output: SolverOutput<K, L, E>) -> Self {
        ModelInput {
            bias: solver_output.bias,
            alphas: solver_output.alphas,
            kernel: solver_output.kernel,
            labels: solver_output.labels,
            examples: solver_output.examples,
        }
    }
}

pub trait Model<K, L, E>: Sized
where K: KernelTrait, L: LabelTrait, E: ExampleTrait {
    fn new(input: ModelInput<K, L, E>) -> Self;
    fn labels(&self) -> (&L, &L);
    fn margin(&self, example: &E) -> f64;

    fn label_for(&self, binary_label: &BinaryLabel) -> &L {
        let labels = self.labels();
        match *binary_label {
            BinaryLabel::First => &labels.0,
            BinaryLabel::Second => &labels.1
        }
    }

    fn predict(&self, example: &E) -> &L {
        let labels = self.labels();
        if self.margin(example) > 0.0 {
            labels.0
        } else {
            labels.1
        }
    }
}
