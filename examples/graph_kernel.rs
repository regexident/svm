// Any copyright is dedicated to the Public Domain.
// http://creativecommons.org/publicdomain/zero/1.0/

//! Example demonstrating custom graph kernel for molecular structure classification.
//!
//! This example shows how to implement a custom example type and kernel
//! for graph-structured data. Here we classify simple molecular graphs
//! using subgraph similarity.

extern crate suvema;

use std::collections::HashSet;

use suvema::cache::hashmap::Cache;
use suvema::example::Trait as ExampleTrait;
use suvema::heuristic::nonlinear::working_set::Heuristic;
use suvema::kernel::Trait as KernelTrait;
use suvema::label::binary::Label;
use suvema::model::binary::nonlinear::borrowed::Model;
use suvema::optimizer::nonlinear::smo::Optimizer;
use suvema::optimizer::nonlinear::Trait;
use suvema::parameters::nonlinear::Parameters;
use suvema::policy::nonlinear::simple::Policy;
use suvema::problem::binary::owned::Problem;
use suvema::step::nonlinear::smo::Step;

/// A simple graph representation for molecules
#[derive(Clone, Debug)]
struct MolecularGraph {
    /// Atoms in the molecule (represented as symbols)
    atoms: Vec<String>,
    /// Edges (bonds) between atoms, represented as pairs of indices
    edges: Vec<(usize, usize)>,
}

impl MolecularGraph {
    fn new(atoms: Vec<String>, edges: Vec<(usize, usize)>) -> Self {
        MolecularGraph { atoms, edges }
    }

    /// Get the degree (number of connections) for each atom
    fn atom_degrees(&self) -> Vec<usize> {
        let mut degrees = vec![0; self.atoms.len()];
        for &(i, j) in &self.edges {
            degrees[i] += 1;
            degrees[j] += 1;
        }
        degrees
    }

    /// Count atoms by type
    fn atom_counts(&self) -> std::collections::HashMap<String, usize> {
        let mut counts = std::collections::HashMap::new();
        for atom in &self.atoms {
            *counts.entry(atom.clone()).or_insert(0) += 1;
        }
        counts
    }
}

/// Implement ExampleTrait for MolecularGraph
impl ExampleTrait for MolecularGraph {
    type Scalar = f64;

    fn dot_product(&self, rhs: &Self) -> Self::Scalar {
        // Simple structural similarity based on size
        let size_diff = (self.atoms.len() as f64 - rhs.atoms.len() as f64).abs();
        let edge_diff = (self.edges.len() as f64 - rhs.edges.len() as f64).abs();
        1.0 / (1.0 + size_diff + edge_diff)
    }
}

// NonlinearExampleTrait is automatically implemented via blanket impl in suvema
// for any type that implements ExampleTrait

/// Graph kernel based on subgraph similarity
#[derive(Clone, Debug)]
struct SubgraphKernel {
    /// Weight for atom type similarity
    atom_weight: f64,
    /// Weight for structural similarity
    structure_weight: f64,
}

impl SubgraphKernel {
    fn new(atom_weight: f64, structure_weight: f64) -> Self {
        SubgraphKernel {
            atom_weight,
            structure_weight,
        }
    }

    /// Compute similarity based on atom composition
    fn atom_similarity(g1: &MolecularGraph, g2: &MolecularGraph) -> f64 {
        let counts1 = g1.atom_counts();
        let counts2 = g2.atom_counts();

        // Collect all atom types
        let all_atoms: HashSet<String> = counts1
            .keys()
            .chain(counts2.keys())
            .cloned()
            .collect();

        // Compute normalized similarity
        let mut total_min = 0;
        let mut total_max = 0;

        for atom in all_atoms {
            let c1 = *counts1.get(&atom).unwrap_or(&0);
            let c2 = *counts2.get(&atom).unwrap_or(&0);
            total_min += c1.min(c2);
            total_max += c1.max(c2);
        }

        if total_max == 0 {
            1.0
        } else {
            total_min as f64 / total_max as f64
        }
    }

    /// Compute similarity based on graph structure (degree distribution)
    fn structure_similarity(g1: &MolecularGraph, g2: &MolecularGraph) -> f64 {
        let deg1 = g1.atom_degrees();
        let deg2 = g2.atom_degrees();

        // Compare degree distributions
        let max_deg = deg1.iter().chain(deg2.iter()).max().unwrap_or(&0);
        let mut hist1 = vec![0; max_deg + 1];
        let mut hist2 = vec![0; max_deg + 1];

        for &d in &deg1 {
            hist1[d] += 1;
        }
        for &d in &deg2 {
            hist2[d] += 1;
        }

        // Compute histogram similarity
        let mut total_min = 0;
        let mut total_max = 0;
        for i in 0..=*max_deg {
            total_min += hist1[i].min(hist2[i]);
            total_max += hist1[i].max(hist2[i]);
        }

        if total_max == 0 {
            1.0
        } else {
            total_min as f64 / total_max as f64
        }
    }
}

impl KernelTrait<MolecularGraph> for SubgraphKernel {
    fn eval(&self, lhs: &MolecularGraph, rhs: &MolecularGraph) -> f64 {
        let atom_sim = Self::atom_similarity(lhs, rhs);
        let struct_sim = Self::structure_similarity(lhs, rhs);

        // Weighted combination of similarities
        self.atom_weight * atom_sim + self.structure_weight * struct_sim
    }
}

fn main() {
    // Create simple molecular graphs
    // Positive class: hydrocarbons (chains)
    // Negative class: alcohols (chains with OH group)

    let problem = Problem::new(
        (
            Label::Positive,
            vec![
                // Ethane: C-C
                MolecularGraph::new(
                    vec!["C".to_string(), "C".to_string()],
                    vec![(0, 1)],
                ),
                // Propane: C-C-C
                MolecularGraph::new(
                    vec!["C".to_string(), "C".to_string(), "C".to_string()],
                    vec![(0, 1), (1, 2)],
                ),
            ],
        ),
        (
            Label::Negative,
            vec![
                // Methanol: C-OH
                MolecularGraph::new(
                    vec!["C".to_string(), "O".to_string()],
                    vec![(0, 1)],
                ),
                // Ethanol: C-C-OH
                MolecularGraph::new(
                    vec!["C".to_string(), "C".to_string(), "O".to_string()],
                    vec![(0, 1), (1, 2)],
                ),
            ],
        ),
    );

    // Set up the optimizer
    let mut optimizer = Optimizer::new(
        Heuristic::default(),
        Step::new(Cache::default()),
        Policy::default(),
    );

    // Create subgraph kernel with equal weights
    let kernel = SubgraphKernel::new(0.5, 0.5);

    // Train the model
    let model = optimizer.optimize(Model::default(&problem, kernel), Parameters::default());

    println!("Training complete!");
    println!("Model: {:?}", model);

    // The trained model can now classify new molecular graphs
    // based on their structural similarity to the training examples
}
