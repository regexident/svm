// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Labels for binary classification.

use std::ops::Not;

use rand;

use label::Trait as LabelTrait;

/// Label for binary classification.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Label {
    /// Positive class label
    Positive,
    /// Negative class label
    Negative,
}

impl Label {
    /// Returns a randomly chosen label
    #[inline]
    pub fn random() -> Label {
        if rand::random::<bool>() {
            Label::Positive
        } else {
            Label::Negative
        }
    }

    /// Returns the label's associated sign (`1.0` or `-1.0`)
    #[inline]
    pub fn sign(&self) -> f64 {
        match *self {
            Label::Positive => 1.0,
            Label::Negative => -1.0,
        }
    }
}

impl LabelTrait for Label {
    #[inline]
    fn is_member_of(&self, rhs: &Self) -> bool {
        self == rhs
    }
}

impl Not for Label {
    type Output = Self;
    #[inline]
    fn not(self) -> Self::Output {
        match self {
            Label::Positive => Label::Negative,
            Label::Negative => Label::Positive,
        }
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use label::Trait as LabelTrait;

    #[test]
    fn debug() {
        expect!(format!("{:?}", Label::Positive)).to(be_equal_to("Positive"));
        expect!(format!("{:?}", Label::Negative)).to(be_equal_to("Negative"));
    }

    #[test]
    fn is_member_of() {
        expect!(Label::Positive.is_member_of(&Label::Positive)).to(be_true());
        expect!(Label::Negative.is_member_of(&Label::Negative)).to(be_true());

        expect!(Label::Positive.is_member_of(&Label::Negative)).to(be_false());
        expect!(Label::Negative.is_member_of(&Label::Positive)).to(be_false());
    }

    #[test]
    fn not() {
        // should not be member of their own exlusive variants:
        expect!(!Label::Negative).to_not(be_equal_to(Label::Negative));
        expect!(!Label::Positive).to_not(be_equal_to(Label::Positive));

        // should be member of others' exlusive variants:
        expect!(!Label::Negative).to(be_equal_to(Label::Positive));
        expect!(!Label::Positive).to(be_equal_to(Label::Negative));
    }
}
