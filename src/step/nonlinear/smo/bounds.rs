// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

pub struct SmoBoundsInput {
    pub c: f64,
    pub tolerance: f64,
    pub equal_signs: bool,
    pub alphas: (f64, f64),
}

pub struct SmoBoundsOutput {
    pub low: f64,
    pub high: f64,
}

pub struct Bounds;

impl Bounds {
    pub fn calculate(input: SmoBoundsInput) -> Option<SmoBoundsOutput> {
        let SmoBoundsInput {
            c,
            tolerance,
            equal_signs,
            alphas,
        } = input;
        let (low, high) = if equal_signs {
            (
                0.0f64.max(alphas.0 + alphas.1 - c),
                c.min(alphas.0 + alphas.1),
            )
        } else {
            (
                0.0f64.max(alphas.1 - alphas.0),
                c.min(c + alphas.1 - alphas.0),
            )
        };
        if (low - high).abs() >= tolerance {
            Some(SmoBoundsOutput { low, high })
        } else {
            None
        }
    }
}
