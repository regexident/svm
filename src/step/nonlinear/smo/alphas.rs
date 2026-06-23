// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

pub struct SmoAlphasInput {
    pub eta: f64,
    pub tolerance: f64,
    pub signs: (f64, f64),
    pub alphas: (f64, f64),
    pub margins: (f64, f64),
    pub bounds: (f64, f64),
}

pub struct SmoAlphasOutput {
    pub alphas: (f64, f64),
}

pub struct Alphas;

impl Alphas {
    pub fn calculate(input: SmoAlphasInput) -> Option<SmoAlphasOutput> {
        let SmoAlphasInput {
            eta,
            tolerance,
            signs,
            alphas,
            margins,
            bounds,
        } = input;
        let new_alpha_j =
            alphas.1 - signs.1 * ((margins.0 - signs.0) - (margins.1 - signs.1)) / eta;
        let new_alpha_j = new_alpha_j.max(bounds.0).min(bounds.1);
        if (alphas.1 - new_alpha_j).abs() < tolerance {
            return None;
        }
        let new_alpha_i = alphas.0 + signs.0 * signs.1 * (alphas.1 - new_alpha_j);
        Some(SmoAlphasOutput {
            alphas: (new_alpha_i, new_alpha_j),
        })
    }
}
