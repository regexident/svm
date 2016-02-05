pub use std::ops::Not;

pub use label::Trait as LabelTrait;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    UnexpectedNanValue,
    UnexpectedZeroValue
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Label {
    First, Second
}

impl LabelTrait for Label {
    fn is_member_of(&self, rhs: &Self) -> bool {
        self == rhs
    }
}

impl Not for Label {
    type Output = Self;
    fn not(self) -> Self::Output {
        match self {
            Label::First => Label::Second,
            Label::Second => Label::First,
        }
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use std::f64;
    use super::*;

    #[test]
    fn debug() {
        expect!(format!("{:?}", Label::First)).to(be_equal_to("First"));
        expect!(format!("{:?}", Label::Second)).to(be_equal_to("Second"));
    }

    #[test]
    fn is_member_of() {
        expect!(Label::First.is_member_of(&Label::First)).to(be_true());
        expect!(Label::Second.is_member_of(&Label::Second)).to(be_true());

        expect!(Label::First.is_member_of(&Label::Second)).to(be_false());
        expect!(Label::Second.is_member_of(&Label::First)).to(be_false());
    }

    #[test]
    fn not() {
        // should not be member of their own exlusive variants:
        expect!(!Label::Second).to_not(be_equal_to(Label::Second));
        expect!(!Label::First).to_not(be_equal_to(Label::First));

        // should be member of others' exlusive variants:
        expect!(!Label::Second).to(be_equal_to(Label::First));
        expect!(!Label::First).to(be_equal_to(Label::Second));
    }
}
