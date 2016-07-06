use std::fmt;

use identifier::Trait as IdentifierTrait;
use problem::binary::Trait as ProblemTrait;
use example::linear::Trait as ExampleTrait;
use weights::Trait as WeightsTrait;
use model::binary::Trait as ModelTrait;
use model::binary::linear::Trait as LinearModelTrait;
use model::binary::linear::optimizable::Trait as OptimizableLinearModelTrait;

use label::binary::Label as BinaryLabel;
use gradient::linear::Gradient;
use model::binary::linear::owned::Model as OwnedModel;

pub struct Model<'a, P>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait
{
    problem: &'a P,
    bias: f64,
    weights: <P::Example as ExampleTrait>::Weights,
}

impl<'a, P> Model<'a, P>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait
{
    #[inline]
    pub fn new(problem: &'a P, bias: f64, weights: <P::Example as ExampleTrait>::Weights) -> Self {
        Model {
            problem: problem,
            bias: bias,
            weights: weights,
        }
    }

    #[inline]
    pub fn default(problem: &'a P) -> Self {
        Model {
            problem: problem,
            bias: 0.0,
            weights: <P::Example as ExampleTrait>::Weights::default(),
        }
    }

    #[inline]
    pub fn to_owned(&self) -> OwnedModel<P::Example> {
        OwnedModel::new(self.bias, self.weights.clone())
    }
}

impl<'a, P> LinearModelTrait for Model<'a, P>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait
{
    #[inline]
    fn bias(&self) -> f64 {
        self.bias
    }

    #[inline]
    fn weights(&self) -> &<P::Example as ExampleTrait>::Weights {
        &self.weights
    }
}

impl<'a, P> OptimizableLinearModelTrait for Model<'a, P>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait
{
    type Identifier = P::Identifier;
    type Identifiers = P::Identifiers;

    #[inline]
    fn update(&mut self, gradient: Gradient<Self::Example>) {
        let Gradient { bias, weights } = gradient;
        self.bias += bias;
        self.weights.apply_gradient(&weights);
    }

    #[inline]
    fn identifiers(&self, label: &BinaryLabel) -> Self::Identifiers {
        self.problem.identifiers(label)
    }

    #[inline]
    fn example(&self, identifier: &Self::Identifier) -> &<Self as ModelTrait>::Example {
        self.problem.example(identifier)
    }
}

impl<'a, P> ModelTrait for Model<'a, P>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait
{
    type Example = P::Example;
    #[inline]
    fn margin(&self, example: &P::Example) -> f64 {
        self.bias + self.weights.dot_product(example)
    }
}

impl<'a, P> fmt::Debug for Model<'a, P>
    where P: 'a + ProblemTrait,
          P::Example: ExampleTrait,
          <P::Example as ExampleTrait>::Weights: fmt::Debug
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}
