pub use std::ops::Not;

pub use label::Trait as LabelTrait;

pub trait Trait: LabelTrait {}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Label<T: Clone + Eq> {
    Inclusive(T),
    Exclusive(T),
}

impl<T> LabelTrait for Label<T>
    where T: Clone + Eq
{
    #[inline]
    fn is_member_of(&self, rhs: &Self) -> bool {
        #![cfg_attr(feature = "lint", allow(match_same_arms))]
        match (self, rhs) {
            (&Label::Inclusive(ref l), &Label::Inclusive(ref r)) |
            (&Label::Exclusive(ref l), &Label::Exclusive(ref r)) => l == r,
            (&Label::Inclusive(ref l), &Label::Exclusive(ref r)) |
            (&Label::Exclusive(ref l), &Label::Inclusive(ref r)) => l != r,
        }
    }
}

impl<T> Trait for Label<T> where T: Clone + Eq {}

impl<T> Not for Label<T>
    where T: Clone + Eq
{
    type Output = Label<T>;
    #[inline]
    fn not(self) -> Label<T> {
        match self {
            Label::Inclusive(value) => Label::Exclusive(value),
            Label::Exclusive(value) => Label::Inclusive(value),
        }
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    #[test]
    fn debug() {
        expect!(format!("{:?}", Label::Inclusive(42))).to(be_equal_to("Inclusive(42)"));
        expect!(format!("{:?}", Label::Exclusive(42))).to(be_equal_to("Exclusive(42)"));
    }

    #[test]
    fn is_member_of() {
        let first = Label::Inclusive(12);
        let second = Label::Inclusive(34);
        let not_first = !first.clone();
        let not_second = !second.clone();

        // should be member of themselves:
        expect!(first.is_member_of(&first)).to(be_true());
        expect!(second.is_member_of(&second)).to(be_true());

        // should not be members of others:
        expect!(first.is_member_of(&second)).to(be_false());
        expect!(second.is_member_of(&first)).to(be_false());

        // should be member of themselves:
        expect!(not_first.is_member_of(&not_first)).to(be_true());
        expect!(not_second.is_member_of(&not_second)).to(be_true());

        // should not be members of others:
        expect!(not_first.is_member_of(&not_second)).to(be_false());
        expect!(not_second.is_member_of(&not_first)).to(be_false());
    }

    #[test]
    fn not() {
        let first = Label::Inclusive(12);
        let second = Label::Inclusive(34);
        let not_first = !first.clone();
        let not_second = !second.clone();

        // should not be equal to their exlusive variants:
        expect!(first == not_first).to(be_false());
        expect!(second == not_second).to(be_false());

        // should be member of others' exlusive variants:
        expect!(first.is_member_of(&not_second)).to(be_true());
        expect!(second.is_member_of(&not_first)).to(be_true());

        // should not be members of inverse variants:
        expect!(first.is_member_of(&not_first)).to(be_false());
        expect!(second.is_member_of(&not_second)).to(be_false());
    }
}
