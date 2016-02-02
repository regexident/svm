pub use std::ops::Not;

pub use label::Label as LabelTrait;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    UnexpectedNanValue,
    UnexpectedZeroValue
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Label {
    First, Second
}

impl Label {
    pub fn from_margin(value: f64) -> Result<Self, Error> {
        if value > 0.0 {
            Ok(Label::First)
        } else if value < 0.0 {
            Ok(Label::Second)
        } else if value == 0.0 {
            Err(Error::UnexpectedZeroValue)
        } else {
            Err(Error::UnexpectedNanValue)
        }
    }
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

impl Into<f64> for Label {
    fn into(self) -> f64 {
        match self {
            Label::First => 1.0,
            Label::Second => -1.0,
        }
    }
}

impl<'a> Into<f64> for &'a Label {
    fn into(self) -> f64 {
        match *self {
            Label::First => 1.0,
            Label::Second => -1.0,
        }
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use std::f64;
    use super::*;

    #[test]
    fn from_margin() {
        expect!(Label::from_margin(1.0)).to(be_equal_to(Ok(Label::First)));
        expect!(Label::from_margin(-1.0)).to(be_equal_to(Ok(Label::Second)));
        expect!(Label::from_margin(0.0)).to(be_equal_to(Err(Error::UnexpectedZeroValue)));
        expect!(Label::from_margin(f64::NAN)).to(be_equal_to(Err(Error::UnexpectedNanValue)));
    }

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

    #[test]
    fn into() {
        let first: f64 = Label::First.into();
        let second: f64 = Label::Second.into();

        expect!(first).to(be_equal_to(1.0));
        expect!(second).to(be_equal_to(-1.0));
    }
}
