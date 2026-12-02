# Type generation and SMIRKS specificity

OpenFF parameters are matched to atoms by SMIRKS patterns. Whether a given parameter is shared across an entire family of molecules or is specific to one ring depends on how much detail about the local environment the SMIRKS pattern contains. `presto` generates bespoke SMIRKS for your molecules — this page is about the options that control how specific they are.

For the recipe-level treatment, see **[How-to → Fit a congeneric series](../how-to/fit-congeneric-series.md)**.

## Bespoke vs transferable SMIRKS

Compare two SMIRKS for a C–C bond:

- General: `[#6X4:1]-[#6X4:2]` — any tetrahedral-carbon to tetrahedral-carbon bond.
- Very sppecific: `[#6X4H3:1]-[#6X4H3:1]` -- the carbon-carbon bond in ethane.

OpenFF's standard force fields use mostly very general SMIRKS, which sacrifices accuracy for chemical generality. `presto` flips this trade-off: bespoke SMIRKS are derived from the actual atoms in your molecule, sacrificing generality for accuracy.

## `max_extend_distance` explained

For each tagged atom in a SMIRKS, `presto` extends the SMARTS pattern outward to include neighbouring atoms. `max_extend_distance` caps how far that extension goes:

```
Tagged bond: A-B
X = an atom one bond from A or B
Y = an atom two bonds from A or B

max_extend_distance = 0       max_extend_distance = 1       max_extend_distance = 2

                                  X       X                     Y-X       X-Y
                                   \     /                         \     /
         A - B                      A - B                       Y-X-A - B-X-Y
                                   /     \                         /     \
                                  X       X                     Y-X       X-Y

max_extend_distance = -1: the entire molecule
```

With `-1` (the default), every atom in the molecule is encoded into every SMIRKS. With `2`, the SMIRKS looks two bonds out from the tagged atoms. With `1`, it looks one bond out.

The smaller the number, the more SMIRKS collisions across molecules in a congeneric series — i.e. the more **parameter sharing** you get.

### Proper torsions

Proper torsions are an exception. Many torsions run through the same central bond, with different end atoms. When each torsion type grows from all four of its atoms, the torsions about one bond get different environments. In a new molecule, some of them can then match bespoke types while others about the same bond do not. The torsions about a bond are trained together, so this mix transfers badly.

For a proper torsion i-j-k-l, the pattern therefore grows from the central atoms j and k only, one bond further than `max_extend_distance`:

```
Tagged torsion: i-j-k-l
X = another neighbour of j or k (i and l are neighbours too)
Y = an atom one bond past i, l or an X

max_extend_distance = 0            max_extend_distance = 1

                                            Y   Y
                                            |   |
          X   X                             X   X
          |   |                             |   |
      i - j - k - l                 Y - i - j - k - l - Y
          |   |                             |   |
          X   X                             X   X
                                            |   |
                                            Y   Y

max_extend_distance = -1: the entire molecule
```

So every torsion about a bond has the same environment, and in a new molecule either all of them match bespoke types or none do. This reaches as far as the old scheme (`presto` 0.9.0 and earlier) did on its furthest side, so the pattern is never less specific than before. At `0`, the pattern is much more specific than the bare 4-atom pattern used before. It includes all neighbours of j and k, and fixes the exact number of hydrogens on j and k.

## How atoms are described

Hydrogens that are not tagged are merged into their heavy atom, because this makes SMARTS matching much faster. Each heavy atom in the pattern, tagged or not, is then described as follows:

- It gets its element, exact degree (`X4` means exactly 4 neighbours, hydrogens included) and formal charge (`+0` for neutral atoms).
- It gets a minimum hydrogen count: the number of its hydrogens in the pattern, tagged ones included. SMARTS writes this as the counts it excludes (`!H0&!H1` means at least 2 hydrogens).

If all the neighbours of an atom are in the pattern, the degree and the minimum hydrogen count together fix its exact number of hydrogens. At the edge of a finite pattern, some neighbours are outside the pattern. There, the minimum counts only the hydrogens in the pattern, so the type says nothing about what the other neighbours are.

The principle behind these rules is that each atom in the pattern is described by its own properties: its element, degree and charge. Bonds keep their orders (`-`, `=`, `#`, and `:` for aromatic bonds). A type tries to say nothing about the identity of atoms outside the pattern (though, for example, including the aromaticity in the bond type does give you more information on the environment). The degree is the number of bonds of the atom. For example, it separates an sp3 carbon from an sp2 carbon at the edge of the pattern. We do not use exact hydrogen counts. At the edge, an exact count would say whether the neighbours outside the pattern are hydrogens. For example, `H0` would say that none of them are. The type would then depend on atoms further away than `max_extend_distance`, and split environments that are the same within the chosen distance. Hence, we use minimum hydrogen counts.

The rest of the graph does not always fix an atom's charge. A carbocation and a carbanion have the same bonds, so without charges they get the same type, at any `max_extend_distance`. With charges, a type never matches an atom with a different charge. If you train both a neutral and a charged form of a molecule, a term gets a type from the other form only when its pattern contains no charged atom. At `-1`, the two forms never share a type.

Types do not carry atom aromaticity. For an atom whose neighbours are all in the pattern, its aromatic bonds (`:`) already show that it is aromatic. At the edge of a finite pattern, an aromatic atom can match a non-aromatic one. For example, at `max_extend_distance: 0` the C-C bond type for the methyl group of toluene also matches the C-C single bond of propene. To tell these apart, increase `max_extend_distance`.

With `-1`, every atom is fully described. A whole-molecule type therefore only matches the molecule it was made for, and never part of a larger molecule. With a finite `max_extend_distance`, the degrees and hydrogen counts stop a type from matching other, non-equivalent atoms in the same environment. For example, the type for the terminal H-C-C-H torsions of butane does not also match the central ones.

## `include` vs `exclude` (mutually exclusive)

`TypeGenerationSettings` has two list fields that filter which parameters get bespoke types at all:

- `include` — only generate bespoke types for SMIRKS matching this list. Everything else stays at the OpenFF default.
- `exclude` — generate bespoke types for everything *except* SMIRKS matching this list.

You can set one or the other, not both. This is enforced by `TypeGenerationSettings.validate_include_exclude`. The default is empty `include` and empty `exclude`, which means "make everything bespoke".

## Why we exclude linear torsions by default

The default `ProperTorsions.exclude` list contains three SMARTS:

```
[*:1]-[*:2]#[*:3]-[*:4]       # triple bond in the middle
[*:1]~[*:2]-[*:3]#[*:4]       # triple bond at the end
[*:1]~[*:2]=[#6,#7,#16,#15;X2:3]=[*:4]   # cumulated double bonds
```

These are torsions across linear (sp-hybridised or cumulated) systems where the dihedral is geometrically ill-defined. Fitting these results in small but non-zero force constants which can produce instabilities during MD.

## Sharing parameters across a congeneric series

For a series of related molecules, set `max_extend_distance` to a finite value for each valence type. We've found that 2 is a reasonable default which allows us to get very similar validation losses for TYK2 ligands compared to completely bespoke types. However, longer ranged patterns will very likely be required for some systems. SMIRKS for substructures shared up to that depth will collapse onto a single parameter, which is then fitted against the combined dataset.

This is intended to reduce noise: chemically equivalent parameters in different molecules can have different fitted values due to per-molecule sampling variance from finite time MD, and sharing forces them to a single consensus value.

For the concrete YAML recipe, see **[Fit a congeneric series](../how-to/fit-congeneric-series.md)**.

## API reference

[`TypeGenerationSettings`](../reference/api/settings.md#presto.settings.TypeGenerationSettings) and the implementation in [`presto.create_types`](../reference/api/create_types.md).
