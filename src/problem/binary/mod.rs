pub mod owned;

use problem::Trait as ProblemTrait;
use label::binary::Label as BinaryLabel;

pub trait Trait: ProblemTrait
    where Self: ProblemTrait<Label = BinaryLabel>
{}
