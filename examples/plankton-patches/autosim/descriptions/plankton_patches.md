# plankton_patches: prey and grazer patches in a drifting layer (synthetic)

Synthetic data generated for this example by a model that is not given. Each trajectory holds two
dimensionless concentration fields on a doubly periodic square of side 48 length units, sampled on
a 48 x 48 grid (spacing 1 length unit) every 1 time unit:

- `prey`: prey (phytoplankton)
- `grazer`: grazers (zooplankton), which feed on the prey

Arrays are laid out as [time, y, x, field]: rows are y, columns are x. The layer moves with a
uniform current. Three constant scalars are given per trajectory, in this order: `current_x` and
`current_y`, the current in length units per time unit along x and y, and `nutrient`, the nutrient
level of the layer, which limits prey growth. The recorded frames start after the initial patches
have evolved for a while.

The input window holds 4 frames; the forecast horizon is 12 frames.
